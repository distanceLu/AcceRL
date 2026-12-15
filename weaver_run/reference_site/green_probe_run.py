"""Bounded placement and concurrency probe on the original GPU4-7 lease.

Each mode runs independent, finite BF16 work. A successful probe can refute
the partition hypothesis. Never modify the shared MPS service configuration.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from weaver_run.git_version import revision
from weaver_run.reference_site.dispatcher.worker import GPU_UUIDS, MPS_PIPE
from weaver_run.reference_site.green_probe_analysis import summarize_graph, summarize_pairs

GPU_IDS = (4, 5, 6, 7)
NVCC = '/usr/local/cuda-13.0/bin/nvcc'
PHASES = ('full', 'train_large', 'infer_large', 'train_large_again')
ROLES = ('train', 'infer')
REPS = 5
SMALL = 16
# mode -> process layout, use site MPS, explicit train/infer percentage
MODES = {
    'one_direct': (('both',), False, None, None),
    'two_direct': (ROLES, False, None, None),
    'two_mps_default': (ROLES, True, None, None),
    'two_mps_100': (ROLES, True, 100, 100),
    'two_mps_95': (ROLES, True, 95, 100),
}
CONTRAST = {
    'paired_mps_100': (ROLES, True, 100, 100),
    'graph_direct': (('graph',), False, None, None),
    'graph_mps_100': (('graph',), True, 100, 100),
}
CONFIGS = {**MODES, **CONTRAST}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def environment(root, gpu=None, mode=None, role=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(
        ('CUDA_', 'NSYS_', 'NVTX_INJECTION', 'PYTHON', 'NVCC_')) and k != 'LD_PRELOAD'}
    e.update(HOME=str(root), TMPDIR=str(root), XDG_CACHE_HOME=str(root),
             CUDA_VISIBLE_DEVICES='', CUDA_CACHE_PATH=str(root / 'cuda_cache'),
             PATH='/usr/local/cuda-13.0/bin:/usr/bin:/bin')
    if gpu is not None:
        roles, mps, tr, inf = CONFIGS[mode]
        need(gpu in GPU_IDS and role in roles, 'invalid child assignment')
        e['CUDA_VISIBLE_DEVICES'] = GPU_UUIDS[GPU_IDS.index(gpu)]
        # An isolated empty directory disables auto-discovery of a default server.
        e['CUDA_MPS_PIPE_DIRECTORY'] = MPS_PIPE if mps else str(root / 'no_server')
        if mps:
            e['CUDA_MPS_LOG_DIRECTORY'] = str(Path(MPS_PIPE).parent / 'log')
            cap = tr if role == 'train' else inf
            if cap is not None:
                e['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(cap)
    return e


def compile_probe(root):
    out = root / 'green_probe'
    need(not out.exists() and not out.is_symlink(), 'stale binary')
    src = REPO / 'weaver_run/engine/green_probe.cu'
    cmd = [NVCC, '-std=c++17', '-O3', '-arch=sm_90', str(src), '-lcuda', '-o', str(out)]
    with (root / 'build.log').open('xb') as log:
        p = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                           timeout=130, env=environment(root))
    if p.returncode:
        raise RuntimeError((root / 'build.log').read_text(errors='replace')[-2000:])
    return dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                binary_sha256=hashlib.sha256(out.read_bytes()).hexdigest(), command=cmd)


def mps_clients(server):
    # Read-only query. Never start/quit a server or change any cap.
    p = subprocess.run(['/usr/bin/nvidia-cuda-mps-control'],
                       input=f'get_client_list {server}\n', text=True,
                       capture_output=True, timeout=4, check=True)
    return set(map(int, p.stdout.split()))


def summarize(records):
    by = {}
    for r in records:
        key = (r['phase'], r['repeat'], r['role'])
        need(key not in by and r['green'] == (r['phase'] != 'full'), 'duplicate or wrong stream')
        need(r['start_ns'] < r['end_ns'] and 0 < r['target_sms'] <= 256, 'bad timing or target')
        need(r['smids'] and len(set(r['smids'])) == len(r['smids']), 'invalid SM list')
        need(r['host_start_ns'] < r['host_end_ns'], 'bad host interval')
        by[key] = r
    need(set(by) == {(p, i, role) for p in PHASES for i in range(REPS) for role in ROLES},
         'incomplete timing matrix')
    for role in ROLES:
        need(len({x['checksum'] for x in records if x['role'] == role}) == 1, 'inconsistent checksum')
    phases = {}
    for p in PHASES:
        t, f = [[by[p, i, role] for i in range(REPS)] for role in ROLES]
        overlaps, shared, elapsed = [], [], []
        def duration(z):
            return statistics.median((x['end_ns'] - x['start_ns']) / 1e6 for x in z)
        for a, b in zip(t, f):
            elapsed.append((max(a['end_ns'], b['end_ns']) - min(a['start_ns'], b['start_ns'])) / 1e6)
            overlaps.append(max(0, min(a['end_ns'], b['end_ns']) - max(a['start_ns'], b['start_ns'])) / 1e6)
            shared.append(len(set(a['active_10us_bins']) & set(b['active_10us_bins'])))
        union = lambda rs: set().union(*(set(x['smids']) for x in rs))
        ts, fs = union(t), union(f)
        targets = [t[0]['target_sms'], f[0]['target_sms']]
        need(all([a['target_sms'], b['target_sms']] == targets for a, b in zip(t, f)), 'unstable targets')
        phases[p] = dict(targets=targets, observed=[len(ts), len(fs)], train_smids=sorted(ts),
                         infer_smids=sorted(fs), common=sorted(ts & fs), union=len(ts | fs),
                         kernel_ms=[duration(t), duration(f)], makespan_ms=statistics.median(elapsed),
                         envelope_overlap_ms=statistics.median(overlaps), common_active_bins=shared,
                         migrations=sum(r.get('migrations', 0) for r in t + f))
    a, b, c = (phases[p] for p in PHASES[1:])
    isolated = all(not x['common'] and x['observed'] == x['targets'] and not x['migrations']
                   for x in (a, b, c))
    switched = (a['observed'][0] > a['observed'][1] and a['observed'] == b['observed'][::-1]
                and a['train_smids'] == b['infer_smids'] == c['train_smids']
                and a['infer_smids'] == b['train_smids'] == c['infer_smids'])
    return dict(phases=phases, disjoint_and_saturated=isolated, reversible=switched,
                simultaneous_samples=all(statistics.median(x['common_active_bins']) > 0 for x in (a, b, c)))


def collect(root, name, server):
    roles, use_mps, _, _ = CONFIGS[name]
    paired = name == 'paired_mps_100'
    graph = name.startswith('graph_')
    folder = root / name
    folder.mkdir()
    children, seen, observations = {}, set(), []
    started = time.monotonic()
    with contextlib.ExitStack() as stack:
        try:
            for gpu in GPU_IDS:
                sync = folder / str(gpu)
                sync.mkdir()
                for role in roles:
                    prefix = sync / role
                    out, err = [stack.enter_context(prefix.with_suffix(s).open('xb'))
                                for s in ('.jsonl', '.log')]
                    lane = 'paired_' + role if paired else role
                    args = [str(root / 'green_probe'), '0', lane, str(SMALL), '6' if paired else str(REPS)]
                    if role in ROLES:
                        args.append(str(sync))
                    children[gpu, role] = subprocess.Popen(
                        args, cwd=root, env=environment(root, gpu, name, role),
                        stdout=out, stderr=err, stdin=subprocess.DEVNULL)
            known = {x.pid for x in children.values()}
            while any(x.poll() is None for x in children.values()):
                if time.monotonic() - started > 85:
                    raise TimeoutError('child probe deadline')
                clients = mps_clients(server)
                need(not (clients - known), 'unrelated MPS activity during probe')
                seen.update(clients)
                observations.append([time.time_ns(), sorted(clients)])
                time.sleep(.12)
        finally:
            for proc in children.values():
                if proc.poll() is None:
                    proc.kill()
            for proc in children.values():
                proc.wait(timeout=5)
            save(folder / 'clients.json', observations)
    results = {}
    for gpu in GPU_IDS:
        jobs = {r: children[gpu, r] for r in roles}
        vals = dict(pids={k: v.pid for k, v in jobs.items()}, exits={k: v.returncode for k, v in jobs.items()})
        pids = set(vals['pids'].values())
        vals['mps_seen'] = sorted(pids & seen)
        vals['mps_verified'] = (any(pids <= set(c) for _, c in observations)
                                if use_mps else bool(observations) and not pids & seen)
        try:
            data = []
            for role, proc in jobs.items():
                prefix = folder / str(gpu) / role
                if proc.returncode:
                    raise ValueError(prefix.with_suffix('.log').read_text(errors='replace')[-680:])
                lines = prefix.with_suffix('.jsonl').read_text().splitlines()
                for line in lines:
                    x = json.loads(line)
                    need(x['pid'] == proc.pid and x['device'] == 0 and
                         (role == 'both' or x['role'] == ('infer' if graph else role)), 'process/role mismatch')
                    need(x['uuid'].lower().removeprefix('gpu-') == GPU_UUIDS[GPU_IDS.index(gpu)][4:],
                         'wrong physical GPU')
                    data.append(x)
            vals['visible_sms'] = {x['role']: x['visible_sms'] for x in data}
            if paired:
                vals.update(summarize_pairs(data))
            elif graph:
                vals.update(summarize_graph(data))
            else:
                vals.update(summarize(data))
                vals['smid_scope'] = 'client-local' if use_mps else 'observed identifiers'
        except (ValueError, KeyError, TypeError) as e:
            vals['error'] = str(e)[:750]
        results[str(gpu)] = vals
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--contrast', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve(strict=True)
    need(root == args.output and root.parent == Path('/mnt/data/lcx1/dong/WEAVER/experiments'),
         'expected a dedicated experiment on the project disk')
    commit = revision(REPO)
    report = dict(git_commit=commit, gpu_ids=list(GPU_IDS), cuda_initialized=False, contrast=args.contrast)
    if args.check_only:
        need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only validation')
        report.update(build=compile_probe(root), valid=True)
        print(json.dumps(report))
        return
    from weaver_run.reference_site.green_probe_queue import verify_lease
    from weaver_run.reference_site.queue_wrapper.training_entry import mps_authorization
    report['lease'] = verify_lease(root, commit, contrast=args.contrast)
    auth = mps_authorization()
    server = auth['server']['pid']
    report['server'] = server
    report['build'] = compile_probe(root)
    (root / 'no_server').mkdir(mode=0o700)
    report['modes'] = {}
    report['complete'] = False
    for mode in (CONTRAST if args.contrast else MODES):
        need(mps_authorization()['server']['pid'] == server, 'MPS identity changed')
        for _ in range(30):
            if not mps_clients(server):
                break
            time.sleep(.1)
        else:
            raise RuntimeError('MPS clients already present')
        report['modes'][mode] = collect(root, mode, server)
        save(root / 'results.json', report)
        print(mode, [r.get('error', 'measured') for r in report['modes'][mode].values()], flush=True)
    report['complete'] = all('error' not in v and v['mps_verified'] for m in report['modes'].values() for v in m.values())
    report['parent_cuda_initialized'] = report.pop('cuda_initialized')
    save(root / 'results.json', report)
    need(report['complete'], 'one or more modes were not verified, inspect results.json')


if __name__ == '__main__':
    main()
