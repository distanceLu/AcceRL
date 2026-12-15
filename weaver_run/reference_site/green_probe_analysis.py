"""Green Contexts graph routing and matched two-client interference controls."""
import statistics

LANES = ('small', 'large', 'full')
CASES = {f'direct_{lane}': (None, lane) for lane in LANES}
CASES.update({f'graph_{src}_to_{dest}': (src, dest) for src in LANES for dest in LANES})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize_graph(records, repeats=5):
    """Conservative classification. Never infer placement from SM counts alone."""
    require(type(repeats) is int and 1 <= repeats <= 24, 'bad repeat count')
    rows = {}
    identities = set()
    dimensions = set()
    checksums = set()
    migrations = 0
    targets = {}
    for r in records:
        phase, rep = r['phase'], r['repeat']
        require(phase in CASES and type(rep) is int and 0 <= rep < repeats, 'bad phase/repeat')
        require((phase, rep) not in rows, 'duplicate result')
        src, dst = CASES[phase]
        require(r['role'] == 'infer' and r['green'] is (dst != 'full'), 'wrong role/launch stream')
        require(r['uuid'] and type(r['pid']) is int and r['pid'] > 0, 'identity missing')
        identities.add((r['uuid'], r['pid'], r['device']))
        dimensions.add((r['device_sms'], r['visible_sms']))
        checksums.add(r['checksum'])
        require(type(r['target_sms']) is int and 0 < r['target_sms'] <= r['device_sms'], 'bad target')
        require(targets.setdefault(dst, r['target_sms']) == r['target_sms'], 'target drift')
        require(0 < r['start_ns'] < r['end_ns'] and 0 < r['host_start_ns'] < r['host_end_ns'], 'clock')
        ids = r['smids']
        require(ids and all(type(x) is int and x >= 0 for x in ids) and ids == sorted(set(ids)),
                'bad SM identities')
        require(type(r['migrations']) is int and r['migrations'] >= 0, 'bad migration count')
        migrations += r['migrations']
        rows[phase, rep] = r
    require(len(rows) == len(CASES) * repeats, 'incomplete capture/launch matrix')
    require(len(identities) == len(dimensions) == len(checksums) == 1, 'mixed processes, devices, or checksums')
    uuid, pid, device = identities.pop()
    physical, visible = dimensions.pop()
    require(0 < visible <= physical and targets['small'] < targets['large'] and
            targets['small'] + targets['large'] == targets['full'] == physical, 'partition mismatch')
    # Identical inputs and device addresses would otherwise make stale observations
    # difficult to distinguish. The C++ side also clears all samples before launch.
    ordered = sorted(rows.values(), key=lambda r: r['host_start_ns'])
    require(all(a['host_end_ns'] <= b['host_start_ns'] and a['end_ns'] <= b['start_ns']
                for a, b in zip(ordered, ordered[1:])), 'duplicate or nonserial timestamps')
    masks = {k: frozenset(r['smids']) for k, r in rows.items()}
    reference = {lane: masks[f'direct_{lane}', 0] for lane in LANES}
    stable = all(masks[f'direct_{lane}', rep] == reference[lane]
                 for lane in LANES for rep in range(repeats))
    separated = (stable and not (reference['small'] & reference['large']) and
                 (reference['small'] | reference['large']) == reference['full'] and
                 all(len(reference[lane]) == targets[lane] for lane in LANES))
    cases = {}
    for phase, (src, dst) in CASES.items():
        samples = [rows[phase, i] for i in range(repeats)]
        sets = [masks[phase, i] for i in range(repeats)]
        cases[phase] = dict(
            capture=src, launch=dst, target_on_launch=targets[dst],
            capture_matches=None if src is None else sum(s == reference[src] for s in sets),
            launch_matches=sum(s == reference[dst] for s in sets),
            observed_per_replay=[len(s) for s in sets],
            observed_union=sorted(set().union(*sets)),
            median_kernel_ms=statistics.median((r['end_ns'] - r['start_ns']) / 1e6 for r in samples))
    same = all(v['launch_matches'] == repeats for v in cases.values() if v['capture'] == v['launch'])
    cross = [v for v in cases.values() if v['capture'] and v['capture'] != v['launch']]
    if not separated or migrations or not same:
        verdict = 'inconclusive'
    elif all(v['capture_matches'] == repeats for v in cross):
        verdict = 'follows_capture'
    elif all(v['launch_matches'] == repeats for v in cross):
        verdict = 'follows_launch'
    else:
        verdict = 'mixed_or_other'
    # On MPS, different contexts can number resources locally. Counts can still
    # distinguish routing among three different sizes, without identifying physical SMs.
    count_route = 'inconclusive'
    if not migrations and all(len(reference[lane]) == targets[lane] for lane in LANES):
        if all(v['observed_per_replay'] == [targets[v['capture']]] * repeats for v in cross):
            count_route = 'follows_capture'
        elif all(v['observed_per_replay'] == [targets[v['launch']]] * repeats for v in cross):
            count_route = 'follows_launch'
    return dict(uuid=uuid, pid=pid, device=device, device_sms=physical, visible_sms=visible, targets=targets,
                repeats=repeats, validated_rows=len(rows), migrations=migrations,
                direct_stable=stable, direct_separable=separated, same_stream_matches=same,
                verdict=verdict, count_route=count_route, cases=cases)


CONTROL = ('same_aa', 'split_ab', 'split_ba', 'same_bb')
POLICIES = ('full', 'static_train', 'static_infer', 'dynamic')
ROLES = ('train', 'infer')
PAIRS = CONTROL + tuple(f'{k}_{role}' for k in POLICIES for role in ROLES)


def expected(phase, role):
    if phase in CONTROL:
        return phase.split('_')[1][ROLES.index(role)], 8192
    policy, heavy = phase.rsplit('_', 1)
    larger = policy == 'static_' + role or (policy == 'dynamic' and heavy == role)
    return ('full' if policy == 'full' else 'large' if larger else 'small'), (32768 if heavy == role else 8192)


def summarize_pairs(records, repeats=6):
    rows, checksums, pids = {}, {}, {}
    for r in records:
        role, phase, rep = r['role'], r['phase'], r['repeat']
        require(phase in PAIRS and role in ROLES and type(rep) is int and 0 <= rep < repeats, 'unknown case')
        key = (phase, rep, role)
        require(key not in rows and r['start_ns'] < r['end_ns'] and r['host_start_ns'] < r['host_end_ns'],
                'duplicate or invalid interval')
        require(pids.setdefault(role, r['pid']) == r['pid'], 'PID drift')
        name, size = expected(phase, role)
        target = dict(a=16, b=16, small=16, full=r['device_sms'], large=r['device_sms'] - 16)[name]
        require(r['partition'] == name and r['blocks'] == size and r['green'] is (name != 'full')
                and r['target_sms'] == target, 'work or partition differs')
        require(r['smids'] and len(set(r['smids'])) == len(r['smids']), 'bad local SM sample')
        require(checksums.setdefault((role, size), r['checksum']) == r['checksum'], 'output mismatch')
        rows[key] = r
    require(len(rows) == len(PAIRS) * repeats * 2 and len(set(pids.values())) == 2, 'incomplete pair')
    require(len({(r['uuid'], r['device'], r['device_sms']) for r in rows.values()}) == 1, 'device drift')
    samples = []
    for phase in PAIRS:
        for i in range(repeats):
            a, b = (rows[phase, i, k] for k in ROLES)
            def span(prefix):
                return (max(a[prefix+'end_ns'], b[prefix+'end_ns'])
                        - min(a[prefix+'start_ns'], b[prefix+'start_ns'])) / 1e6
            samples.append(dict(phase=phase, repeat=i, wall_ms=span('host_'), device_ms=span(''),
                                launch_gap_ms=abs(a['start_ns'] - b['start_ns']) / 1e6,
                                train_ms=(a['end_ns']-a['start_ns'])/1e6, infer_ms=(b['end_ns']-b['start_ns'])/1e6,
                                active_bins=len(set(a['active_10us_bins']) & set(b['active_10us_bins'])),
                                local_sm_counts=[len(a['smids']), len(b['smids'])]))
    result = dict(rows=len(rows), samples=samples, physical_id_overlap='unknown')
    for field in ('wall_ms', 'device_ms'):
        vals = {(s['phase'],s['repeat']):s[field] for s in samples}
        controls = {p:statistics.median(vals[p,i] for i in range(repeats)) for p in CONTROL}
        costs = {p:[sum(vals[p+'_'+role,i] for role in ROLES) for i in range(repeats)] for p in POLICIES}
        result[field] = dict(control_medians=controls, policy_paired_totals=costs,
                             median_total={p:statistics.median(v) for p,v in costs.items()})
    return result
