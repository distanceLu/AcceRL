"""CPU-only diagnostics for a single panel of fixed OpenVLA-OFT inputs.

All outputs are additive sums over probe rows, indexed [state, chunk position,
action dimension]. Pool the same fields over ranks and panels before computing
means. State 0 is the entry policy on this panel. No observation or action can
be substituted between states.
"""
from collections import deque


def _check(condition, reason):
    if not condition:
        raise ValueError('fixed policy probe: ' + reason)


def _motion(now, start, previous, last, prefix, fields):
    """Per-position motion in either probability or centered logprob space."""
    delta = now - previous
    step_sq = delta.square().sum(-1)
    net_sq = (now - start).square().sum(-1)
    fields[prefix + 'step_sq'] = step_sq
    fields[prefix + 'step_norm'] = step_sq.sqrt()
    fields[prefix + 'net_sq'] = net_sq
    fields[prefix + 'net_norm'] = net_sq.sqrt()

    two = delta + last
    two_sq = two.square().sum(-1)
    dot = (delta * last).sum(-1)
    prior_sq = last.square().sum(-1)
    # Ignore machine-scale residuals in otherwise stationary distributions.
    live = (step_sq > 1.e-24) & (prior_sq > 1.e-24)
    scale = (step_sq * prior_sq).sqrt().clamp_min(1.e-24)
    fields[prefix + 'two_sq'] = two_sq
    fields[prefix + 'two_norm'] = two_sq.sqrt()
    fields[prefix + 'dot'] = dot
    fields[prefix + 'turn_n'] = live
    fields[prefix + 'cos_sum'] = (dot / scale).clamp(-1., 1.) * live
    fields[prefix + 'reverse'] = live & (dot < 0)
    # Backtrack means closer to t-2. Overshoot tests crossing the plane
    # through t-2 perpendicular to the first step, even on a long return.
    fields[prefix + 'backtrack'] = live & (two_sq < prior_sq)
    fields[prefix + 'overshoot'] = live & ((two * last).sum(-1) < 0)
    return delta


def summarize(logits, actions, mask, old_logp=None, behavior=None):
    """Compare S >= 3 policies on N rows without modifying them or autograd.

    logits: finite CPU action logits [S,N,8,7,256], temperature already
        applied. Normalized log probabilities work as well.
    actions: sampled relative vocabulary indices [N,8,7] in [0,255].
    mask: boolean valid actions [N,8]. Padded values are ignored.
    old_logp: optional stored sampled behavior log probabilities [N,8,7].
    behavior: optional full behavior logits [N,8,7,256], on the same scale
        as logits. The pair of axes 8,7 may be flattened to 56 on any input.

    kl_* is exact categorical KL(reference || current), k1_* is the signed
    log reference/current ratio for the sampled token. For k1_behavior the
    stored old_logp takes precedence. mean_bin uses ascending vocabulary order,
    before the model's bin reversal and physical action conversion.

    Divide pooled sums by n. For lagged metrics skip the first lag states,
    which have zero placeholders. For motion use states >= 1, for two-step
    and turn statistics >= 2. Unprefixed motion uses log probabilities
    centered across bins, p_ uses probabilities. cos_sum/turn_n averages
    local cosines for nonstationary pairs, reverse/n includes stationary
    positions. For a single concatenated-vector cosine pool dot[t] and
    divide by sqrt(step_sq[t-1] * step_sq[t]). net_norm/path_norm compares
    the sum of individual displacements with the sum of lengths traveled.
    """
    import torch

    def cpu(t):
        return isinstance(t, torch.Tensor) and t.device.type == 'cpu'

    _check(cpu(mask) and mask.ndim == 2 and mask.shape[1] == 8 and mask.dtype == torch.bool,
           'expected CPU bool mask [N,8]')
    rows = len(mask)

    def layout(x, leading, trailing, label):
        forms = [(*leading, rows, 8, 7, *trailing), (*leading, rows, 56, *trailing)]
        _check(cpu(x) and tuple(x.shape) in forms, f'{label} shape or device')
        return x.detach().reshape(forms[0])

    _check(cpu(logits) and logits.ndim >= 1 and len(logits) >= 3 and logits.is_floating_point(),
           'expected at least three CPU policy states')
    steps = len(logits)
    logits = layout(logits, (steps,), (256,), 'policy')
    act = layout(actions, (), (), 'actions')[mask]
    _check(act.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
           and ((act >= 0) & (act.long() < 256)).all(), 'action bucket outside [0,255]')
    index = act.long().unsqueeze(-1)
    positions = mask.nonzero(as_tuple=True)[1]

    def policy(x):
        _check(x.is_floating_point(), 'floating point logits required')
        lp = x[mask].double().log_softmax(-1)
        _check(torch.isfinite(lp).all(), 'nonfinite log probability')
        return lp, lp.exp(), lp.gather(-1, index).squeeze(-1)

    sampled = None
    if old_logp is not None:
        old = layout(old_logp, (), (), 'old logp')[mask]
        _check(old.is_floating_point() and torch.isfinite(old).all() and (old <= 0.).all(),
               'invalid sampled log probability')
        sampled = old.double()
    behavior_ref = None
    if behavior is not None:
        behavior_ref = policy(layout(behavior, (), (256,), 'behavior'))
        if sampled is None:
            sampled = behavior_ref[2]

    # Stream states. Carry just enough history for a four-Adam lag, even
    # when the fixed panel spans multiple outer training rounds.
    history = deque(maxlen=4)
    bins = torch.arange(256, dtype=torch.float64)
    out = {}
    for t, raw in enumerate(logits):
        current = lp, p, chosen = policy(raw)
        clr = lp - lp.mean(-1, keepdim=True)
        if t == 0:
            anchor = current
            origin = prev_clr = clr
            delta = p_delta = torch.zeros_like(p)
        prev = history[-1] if t else current
        fields = dict(n=torch.ones_like(chosen), entropy=-(p * lp).sum(-1), max_p=p.amax(-1),
                      mean_bin=(p * bins).sum(-1))
        refs = {'start': anchor, 'prev': prev}
        if t >= 2:
            refs['lag2'] = history[-2]
        if t >= 4:
            refs['lag4'] = history[-4]
        if behavior_ref is not None:
            refs['behavior'] = behavior_ref
        for name, (old_lp, prob, token) in refs.items():
            fields['kl_' + name] = (prob * (old_lp - lp)).sum(-1).clamp_min(0.)
            if name in ('start', 'prev'):
                fields['k1_' + name] = token - chosen
                fields['tv_' + name] = .5 * (prob - p).abs().sum(-1)
                fields['flip_' + name] = old_lp.argmax(-1) != lp.argmax(-1)
        if sampled is not None:
            fields['k1_behavior'] = sampled - chosen
        delta = _motion(clr, origin, prev_clr, delta, '', fields)
        p_delta = _motion(p, anchor[1], prev[1], p_delta, 'p_', fields)
        for key, value in fields.items():
            if key not in out:
                out[key] = torch.zeros(steps, 8, 7, dtype=torch.float64)
            out[key][t].index_add_(0, positions, value.double())
        history.append(current)
        prev_clr = clr

    for prefix in ('', 'p_'):
        out[prefix + 'path_norm'] = out[prefix + 'step_norm'].cumsum(0)
        for key in ('two_sq', 'two_norm'):
            out[prefix + key][:2] = 0.
    for lag in (2, 4):
        out.setdefault(f'kl_lag{lag}', torch.zeros_like(out['n']))
    _check(all(torch.isfinite(x).all() for x in out.values()), 'nonfinite reduction')
    return out
