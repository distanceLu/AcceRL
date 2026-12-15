"""Optional parallel execution of the original four Spatial shards.

A lane is one independent evaluator. Group both decoders for one state, never
redistribute across devices, and reconstruct the exact case order on the host.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from weaver_run.reference_site.weaver_spatial_p0_eval import paired_subset_cases, summarize_rows


def check(condition, message):
    if not condition:
        raise ValueError(message)


def worker_name(card, lane):
    return f"eval-{card + 4 * lane}"


def split(cases, hashes, lane, width=2):
    from frozen_policy_eval import digest
    check(type(width) is int and width in (2, 4, 6) and type(lane) is int and 0 <= lane < width,
          "Invalid evaluation lane")
    index = {}
    positions = []
    check(len(cases) == len(hashes) and {c['pair_id'] for c in cases} == set(hashes),
          "Missing or duplicate reference cases")
    for i, c in enumerate(cases):
        key = (c['repeat'], c['task_id'], c['initial_state_id'])
        group, modes = index.setdefault(key, (len(index), set()))
        check(c['mode'] not in modes, "Repeated mode in state group")
        modes.add(c['mode'])
        if group % width == lane:
            positions.append(i)
    check(positions and all(m == {'greedy', 'stochastic'} for _, m in index.values()),
          "Each state must have both decoders")
    selected = [cases[i] for i in positions]
    subset = {x['pair_id']: hashes[x['pair_id']] for x in selected}
    descriptor = dict(index=lane, count=width, positions=positions, parent_cases=digest(cases),
                      parent_states=digest(hashes))
    return selected, subset, descriptor


def original_shards(reference, task_ids):
    from frozen_policy_eval import make_plan
    checkpoints = [dict(name=n, sha256='0'*64, metadata={}, path='case-template')
                   for n in ('baseline', 'final')]
    modes = ['greedy', 'stochastic']
    cases = make_plan(checkpoints, benchmark='libero_spatial', modes=modes, all_spatial_tasks=True)['cases']
    rows = [r for i in range(4) for r in reference[i]]
    return [paired_subset_cases(cases, rows, task_ids, i, 4, modes) for i in range(4)]


def supervise(commands, deadline):
    """Own only our direct children. Do not signal other workers or the job's process group."""
    children = {}
    try:
        for key, (cmd, env, _) in commands.items():
            if time.time() >= deadline:
                raise TimeoutError("No time to launch Spatial workers")
            children[key] = subprocess.Popen(cmd, env=env)
        pending = set(children)
        while pending:
            for key in tuple(pending):
                process = children[key]
                code = process.poll()
                if code is not None:
                    if code:
                        raise subprocess.CalledProcessError(code, process.args)
                    pending.remove(key)
            if pending:
                if time.time() >= deadline:
                    raise TimeoutError("Spatial lane deadline reached")
                time.sleep(0.2)
        return {key: child.pid for key, child in children.items()}
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        for child in children.values():
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def combine(card, gpu, cases, hashes, docs, pids):
    """Validate all workers against the independent Stage 1C plan before merging."""
    from frozen_policy_eval import digest
    width = len(docs)
    check(width in (2, 4, 6) and width == len(pids) == len(set(pids)), "Expected distinct evaluators")
    rows = [None] * len(cases)
    common = None
    workers = []
    for lane, (doc, pid) in enumerate(zip(docs, pids)):
        subset, states, expected = split(cases, hashes, lane, width)
        ident = dict(doc['identity'])
        check(doc['complete'] and doc['gpu'] == gpu and ident['shard_index'] == card and
              ident['num_shards'] == 4 and ident['inference_batch_size'] == 1 and
              ident['first_action_trace_version'] == 1 and ident['eval_backend']['profile'] == 'no_cudnn_sdp'
              and ident['eval_backend']['cudnn_sdp'] is False, "Unexpected worker identity")
        check(ident.pop('lane') == expected and ident.pop('cases_sha256') == digest(subset)
              and ident.pop('paired_state_hashes_sha256') == digest(states), "Lane receipt differs from plan")
        render = doc['renderer']
        check(render['pid'] == pid and render['worker'] == worker_name(card, lane)
              and render['cuda_visible_devices'] == gpu and render['backend'] == 'egl'
              and render['requested']['uuid'] == gpu and int(render['requested']['physical_gpu']) == card+4
              and render['requested']['pci'] == render['actual']['pci'], "Unverified lane renderer")
        sessions = doc['trace_sessions']
        audit = doc['load_audit']
        check(len(sessions) == 1 and sessions[0]['first_row'] == 0
              and audit['weights_sha256'] == ident['weights_sha256']
              and audit['policy_step'] == ident['policy_step'], "Invalid lane weight receipt")
        receipt = (ident, audit, sessions[0])
        if common is None:
            common = receipt
        check(common == receipt, "Workers loaded different evaluation settings or models")
        check(len(doc['rows']) == len(subset), "Incomplete lane")
        for row, case, i in zip(doc['rows'], subset, expected['positions']):
            check(rows[i] is None and all(row[k] == value for k, value in case.items())
                  and row['initial_state_hash'] == states[case['pair_id']]
                  and row['first_action']['model_sha256'] == sessions[0]['model_sha256'],
                  "Wrong device, lane, order or model for the case")
            rows[i] = row
        workers.append(dict(lane=lane, renderer=render, identity=doc['identity'],
                            trace_session=sessions[0], load_audit=audit))
    check(all(rows), "Missing cases after reassembly")
    identity, load, trace = common
    by_mode, per_task = summarize_rows(rows, ['greedy', 'stochastic'])
    return dict(complete=True, gpu=gpu, identity=dict(identity, cases_sha256=digest(cases),
                paired_state_hashes_sha256=digest(hashes), eval_workers_per_gpu=width),
                load_audit=load, workers=workers, model_sha256=trace['model_sha256'],
                rows=rows, by_mode=by_mode, per_task=per_task)


def run(root, reference, task_ids, gpus, make_command, write, deadline, width=2):
    check(type(width) is int and width in (2, 4, 6), "Invalid evaluator count")
    parents = original_shards(reference, task_ids)
    commands = {(i, lane): make_command(i, lane) for lane in range(width) for i in range(4)}
    pids = supervise(commands, deadline)
    check(len(set(pids.values())) == 4 * width, "Incorrect evaluator count")
    shards = []
    merged = []
    for i, (cases, hashes) in enumerate(parents):
        docs = [json.loads(Path(commands[i, j][2]).read_bytes()) for j in range(width)]
        merged.append(combine(i, gpus[i], cases, hashes, docs, [pids[i,j] for j in range(width)]))
    check(len({d['model_sha256'] for d in merged}) == 1 and
          all(d['load_audit'] == merged[0]['load_audit'] for d in merged), "Cross-card weights differ")
    for i, data in enumerate(merged):
        target = root / f"public_p0_weaver_shard{i}.json"
        write(target, data)
        shards.append(target)
    return shards

