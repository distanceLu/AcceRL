"""Reference admission and retry contracts with a temporary experiment directory."""
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
needs_fcntl_stub = os.name != 'posix' and 'fcntl' not in sys.modules
if needs_fcntl_stub:
    sys.modules['fcntl'] = types.SimpleNamespace()
try:
    import launch
    from reference_site import cli as site
finally:
    if needs_fcntl_stub:
        del sys.modules['fcntl']


class ReferenceEvalDefaultTests(unittest.TestCase):
    options = dict(model_free=True, num_eval_workers=0, benchmark='libero_10',
                   all_spatial_tasks=True, pretrained_policy='trajall')
    flag = '--eval-workers-per-gpu'

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        (self.root / 'mps.json').write_bytes(b'{}')
        commit = 'b' * 40
        self.jobs = {}

        def create(job, queue):
            self.assertNotIn(job['submission_id'], self.jobs)
            row = dict(job, state='queued', id=job['submission_id'], created_ns=1,
                       argv_json=json.dumps(job['argv']))
            self.jobs[job['submission_id']] = row
            return row

        stack.enter_context(patch.multiple(
            site, HOME=self.root, EXPERIMENTS=self.root, PARENT=self.root,
            CHECKOUT=self.root / 'code', PROFILES={'restore': {'mps_receipt': site.digest(b'{}')}},
            revision=lambda *args: commit, published=lambda *args, **kwargs: commit,
            source_revision=lambda repo, head, requested: requested or head,
            lookup=self.jobs.get, QUEUE=self.root / 'queue',
            make_spec=partial(site.make_spec, checkout=HERE.parent)))
        stack.enter_context(patch.object(site, 'create', create))
        for name in ('ready', 'handoff_verified', 'check_record', 'pin_worktree'):
            stack.enter_context(patch.object(site, name))

    def assertWidth(self, record, width):
        self.assertEqual(record.get('eval_workers_per_gpu', 1), width)
        argv = record['job']['argv']
        if width == 1:
            self.assertNotIn('eval_workers_per_gpu', record)
            self.assertNotIn(self.flag, argv)
        else:
            self.assertEqual(argv[argv.index(self.flag) + 1], str(width))

    def test_new_experiment_freezes_width_only_for_full_current_trajall(self):
        cases = [({}, 8), ({'pretrained_policy': 'default'}, 1),
                 ({'all_spatial_tasks': False}, 1), ({'source_commit': 'b' * 40}, 1),
                 ({'benchmark': 'libero_spatial', 'pretrained_policy': 'default'}, 1)]
        cases += [({'eval_workers_per_gpu': n}, n) for n in (1, 2, 4, 8)]
        cases.append(({'source_commit': 'b' * 40, 'eval_workers_per_gpu': 2}, 2))
        for index, (overrides, width) in enumerate(cases):
            with self.subTest(overrides=overrides):
                label = f'fresh-{index}'
                site.start('restore', label, **dict(self.options, **overrides))
                self.assertWidth(site.recorded(label), width)

    def test_retries_reuse_frozen_width_for_prepared_queued_and_running(self):
        for width in (1, 2, 4, 8):
            label = f'existing-{width}'
            site.start('restore', label, eval_workers_per_gpu=width, **self.options)
            job_id = 'weaver-run-' + label
            original = (self.root / label / 'experiment.json').read_bytes()
            del self.jobs[job_id]
            self.assertEqual(site.start('restore', None, **self.options)['id'], label)
            for state in ('queued', 'running'):
                self.jobs[job_id]['state'] = state
                for retry_label in (label, None):
                    with self.subTest(width=width, state=state, retry_label=retry_label):
                        self.assertEqual(site.start('restore', retry_label, **self.options)['job'], job_id)
            with self.assertRaisesRegex(ValueError, '另一配置'):
                site.start('restore', label, eval_workers_per_gpu=2 if width == 1 else 1, **self.options)
            self.assertEqual((self.root / label / 'experiment.json').read_bytes(), original)
        self.assertEqual(len(self.jobs), 4)
        self.jobs[job_id]['state'] = 'succeeded'
        result = site.start('restore', None, **self.options)
        self.assertNotEqual(result['id'], label)
        self.assertWidth(site.recorded(result['id']), 8)

    def test_cpu_admission_uses_new_job_width_and_preserves_explicit_one(self):
        for overrides, width in (({}, 8), ({'eval_workers_per_gpu': 1}, 1),
                                 ({'pretrained_policy': 'default'}, 1)):
            store = types.SimpleNamespace(create=lambda **job: dict(job, id=1, state='queued'))
            with self.subTest(overrides=overrides), patch.object(site, 'check_record') as validate, \
                    patch.object(site, 'CHECKOUT', HERE.parent), \
                    patch.object(sys, 'path', sys.path.copy()), \
                    patch.dict(sys.modules, store=types.SimpleNamespace(QueueStore=lambda path: store)):
                result = site.offline_check('restore', **dict(self.options, **overrides))
                self.assertWidth(validate.call_args.args[0], width)
                self.assertEqual(result['eval_workers_per_gpu'], width)

    def test_generic_reference_entry_forwards_explicit_one_and_routes_full_trajall_check(self):
        cli = ['--model-free', '--num-eval-workers', '0', '--benchmark', 'libero_10',
               '--all-spatial-tasks', '--pretrained-policy', 'trajall']
        for action in ('original', 'check'):
            for flags in ([], [self.flag, '1']):
                with self.subTest(action=action, flags=flags), patch.object(sys, 'argv', ['run.sh', action, *cli, *flags]), \
                        patch.object(launch.socket, 'gethostname', return_value=launch.REFERENCE_SERVER), \
                        patch.object(launch, 'allocated', side_effect=AssertionError('expected site CPU admission')), \
                        patch.object(os, 'execv', side_effect=InterruptedError) as execute:
                    with self.assertRaises(InterruptedError):
                        launch.main()
                    argv = execute.call_args.args[1]
                    self.assertEqual(argv[4], action)
                    if flags:
                        self.assertEqual(argv[argv.index(self.flag) + 1], '1')
                    else:
                        self.assertNotIn(self.flag, argv)

    def test_default_check_for_other_configs_keeps_portable_cpu_validation(self):
        cases = [(launch.REFERENCE_SERVER, []),
                 ('other-server', ['--model-free', '--num-eval-workers', '0', '--benchmark', 'libero_10',
                                   '--all-spatial-tasks', '--pretrained-policy', 'trajall'])]
        for host, flags in cases:
            with self.subTest(host=host), patch.object(sys, 'argv', ['run.sh', 'check', *flags]), \
                    patch.object(launch.socket, 'gethostname', return_value=host), \
                    patch.object(launch, 'allocated', side_effect=InterruptedError) as allocated, \
                    patch.object(os, 'execv', side_effect=AssertionError('unexpected site dispatch')):
                with self.assertRaises(InterruptedError):
                    launch.main()
                allocated.assert_called_once_with(True)

    def test_site_check_parser_distinguishes_omission_from_explicit_one(self):
        (self.root / '.owner').write_text('WEAVER server catalog v1\n')
        for flags, requested in (([], None), ([self.flag, '1'], 1)):
            with self.subTest(flags=flags), patch.object(sys, 'argv', ['run.sh', 'check', *flags]), \
                    patch.object(site.socket, 'gethostname', return_value=launch.REFERENCE_SERVER), \
                    patch.object(os, 'getuid', create=True, return_value=1004), \
                    patch.object(site, 'EXPERIMENTS') as experiments, \
                    patch.object(site, 'offline_check', side_effect=InterruptedError) as check:
                experiments.resolve.return_value = experiments
                experiments.stat.return_value.st_uid = 1004
                with self.assertRaises(InterruptedError):
                    site.main()
                self.assertEqual(check.call_args.kwargs['eval_workers_per_gpu'], requested)
