"""Explicit GRPO + GIPO experiment on the pinned OpenVLA-OFT actor only.

Keep the old sampled logp, masking, GRPO advantages, per-trajectory
normalization, and the actor/rollout clocks unchanged. No reference policy.
The isolated loss overlay is both installed and verified by matched.py.
"""
import ast
import hashlib
import json
import math
from pathlib import Path

LOSS = 'rlinf/algorithms/losses.py'
PIN = '92eaa111b77af96c7041a94edf30d9f32d767f351a3449f55d1a3c45634d4cf6'
ENGINE = Path(__file__).resolve().parents[2] / 'engine' / 'jit_gae.py'
METRICS = ('gipo_gate', 'gipo_multiplier', 'gipo_gate_lt_half', 'ppo_shadow_clip')


def _require(ok, reason):
    if not ok:
        raise ValueError('GIPO: ' + reason)


def spec(sigma):
    _require(sigma in (.5, 1.), 'unknown sigma')
    return dict(advantage='grpo', surrogate='gipo', sigma=sigma, detach_gate=True,
                level='token', gate_ratio_floor=1.e-9, hard_clip=False,
                diagnostic_ratio_log_max=60., version=1,
                engine_sha256=hashlib.sha256(ENGINE.read_bytes()).hexdigest())


def patch(raw, sigma):
    _require(hashlib.sha256(raw).hexdigest() == PIN, 'unverified loss source')
    # Keep the actor namespace self-contained. Embed the actual WEAVER helper
    # from this job's source snapshot, without importing the training engine.
    objective = spec(sigma)
    code = ENGINE.read_text(encoding='utf8')
    helper, = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)
               and n.name == 'gipo_weight']
    function = ast.get_source_segment(code, helper)
    source = raw.decode('utf8')
    first = source.index('def compute_ppo_actor_loss(')
    start = source.index('    ratio = torch.where(loss_mask, torch.exp(log_ratio), 0)', first)
    end = source.index('    metric_policy_loss_abs = loss_agg_func(', start)
    _require(source.count('    policy_loss = torch.max(policy_loss1, policy_loss2)', start, end) == 1,
             'unknown PPO objective')
    # Only the legacy ratio diagnostics need to exponentiate x separately.
    # Restrict that diagnostic to stay finite for large, inessential tails.
    s = source[:start] + f'''    if clip_ratio_c is not None or rollout_logprobs is not None or critic_warmup:
        raise ValueError("GIPO requires the pinned actor-only loss")
    multiplier, gate = gipo_weight(log_ratio, sigma={sigma!r}, return_gate=True)
    policy_loss = -advantages * multiplier
    ratio = torch.where(loss_mask, log_ratio.detach().clamp_max(60.).exp(), 0.)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
    shadow_clip = (-advantages * ratio) < (-advantages * clipped_ratio)
    dual_clip_mask = torch.zeros_like(shadow_clip)

''' + source[end:]
    def replace(text, old, new):
        _require(text.count(old) == 1, 'ambiguous loss overlay')
        return text.replace(old, new)
    s = replace(s, '    clip_mask = policy_loss1.detach() < policy_loss2.detach()\n'
                '    dual_clip_mask = (dual_clip_mask * loss_mask).bool()',
                '    clip_mask = torch.zeros_like(shadow_clip)\n'
                '    dual_clip_mask = (dual_clip_mask * loss_mask).bool()')
    fast = '            "actor/clip_fraction": torch.tensor(0.0, device=logprobs.device),\n'
    s = replace(s, fast, fast + ''.join(f'            "actor/{k}": logprobs.new_zeros(()),\n'
                                        for k in METRICS))
    anchor = '        "actor/approx_kl": approx_kl.detach(),\n        "actor/clip_fraction": clip_fraction.detach(),\n'
    extras = ['gate', 'multiplier.detach()', '(gate < 0.5).float()', 'shadow_clip.float()']
    s = replace(s, anchor, anchor + ''.join(
        f'        "actor/{k}": masked_mean({expression}, loss_mask_for_metrics),\n'
        for k, expression in zip(METRICS, extras, strict=True)))
    out = (s + f'\n\n{function}\n\n_weaver_gipo_spec = {objective!r}\n').encode('utf8')
    compile(out, LOSS, 'exec')
    return out


def pool(rows, sigma):
    """Micro means are zero for pure padding. Aggregate by valid tokens."""
    actions = sum(m['valid_actions'] for m in rows)
    _require(actions > 0 and all(m['clip_fraction'] == 0. for m in rows), 'hard clipping or empty batch')
    result = {}
    for key in METRICS:
        upper = math.exp(sigma**2 / 2) if key == 'gipo_multiplier' else 1.
        _require(all(0 <= m[key] <= upper + 1.e-6 and (m['valid_actions'] or m[key] == 0.)
                     for m in rows), 'invalid diagnostic ' + key)
        result[key] = math.fsum(m[key] * m['valid_actions'] for m in rows) / actions
    return result


def evidence(work, trace, sigma):
    _require(trace['valid'], 'incomplete training trace')
    stream = {}
    for r in range(4):
        p = Path(work) / 'lag' / f'actor{r}.jsonl'
        raw = p.read_bytes()
        _require(p.resolve(strict=True) == p and
                 hashlib.sha256(raw).hexdigest() == trace['log_sha256']['lag/' + p.name], 'log changed')
        for row in map(json.loads, raw.splitlines()):
            if row['event'] == 'update':
                stream.setdefault((row['step'], row['index']), []).extend(row['micro'])
    updates = []
    for c in trace['cycles']:
        for u in c['updates']:
            rows = stream.pop((c['step'], u['index']))
            _require(len(rows) == 4 * u['micro_batches_per_rank'] and
                     7*sum(m['valid_actions'] for m in rows) == u['valid_tokens'], 'update mismatch')
            values = pool(rows, sigma)
            if u['lag'] == 0:
                _require(abs(values['gipo_gate']-1) < 1.e-4 and
                         abs(values['gipo_multiplier']-1) < 1.e-3, 'unexpected same-policy gap')
            updates.append(dict(step=c['step'], index=u['index'], adam_before=u['adam_before'],
                                tokens=u['valid_tokens'], **values))
    _require(not stream and len(updates) == len(trace['cycles']) * 4, 'missing or extra updates')
    return dict(valid=True, objective=spec(sigma), updates=updates)
