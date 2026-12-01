"""Queue integration tests for frozen evaluation on the four reserved GPUs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'parallel_eval'))
import queue_entry as queue
import plan_contract as contract
from test_parallel_contract_cpu import BASE, TOKEN, episode_row, make_plan
from test_parallel_supervisor_cpu import completion_reports


class QueueEvaluationConcurrencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform == 'win32':
            # launch imports fcntl for Linux admission locks; these tests only use its argument definitions.
            platform_import = mock.patch.dict(sys.modules, fcntl=mock.Mock())
            platform_import.start()
            cls.addClassCleanup(platform_import.stop)

    def test_queue_parser_forwards_nondefault_and_preserves_legacy_argv(self):
        for count in (1, 2, 4, 8):
            argv = ['queue_entry.py', '--source', '.', '--root', '.', '--git-commit', 'a' * 40]
            if count != 1:
                argv += ['--eval-workers-per-gpu', str(count)]
            with self.subTest(count=count), mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(queue, 'run', return_value=0) as run:
                self.assertEqual(queue.main(), 0)
                args = run.call_args.args[0]
                command = queue.evaluation_command(args, 7200)
                if count == 1:
                    self.assertNotIn('--workers-per-gpu', command)
                else:
                    self.assertIn('--workers-per-gpu', command)
                    self.assertEqual(command[command.index('--workers-per-gpu') + 1], str(count))

    def test_validate_only_records_requested_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for count in (2, 4, 8):
                argv = ['queue_entry.py', '--source', '.', '--root', tmp, '--git-commit', 'a' * 40,
                        '--model-free', '--validate-only', '--eval-workers-per-gpu', str(count)]
                with self.subTest(count=count), mock.patch.object(sys, 'argv', argv), \
                        mock.patch.object(queue.training, 'validate', return_value={}), \
                        mock.patch.object(queue.training, 'log') as log:
                    self.assertEqual(queue.main(), 0)
                    self.assertEqual(log.call_args.kwargs['validation']['eval_workers_per_gpu'], count)

    def write_complete(self, root, count):
        plan = make_plan()
        shards = contract.make_shards(plan, workers_per_gpu=count)
        by_pair = {pair: w['worker_index'] for w in shards['workers'] for pair in w['assigned_pair_ids']}
        rows = [episode_row(plan, shards, by_pair[case['pair_id']], ck['name'], case)
                for ck in plan['checkpoints'] for case in plan['cases']]
        summary = BASE.summarize(plan, rows)
        summary.update(cleanup={'survivors': [], 'errors': []}, run_token=TOKEN, shards_sha256=shards['sha256'],
                       initial_state_count=50, modes=plan['modes'],
                       checkpoint_sha256={c['name']: c['sha256'] for c in plan['checkpoints']})
        out = root / 'policy_eval'
        out.mkdir()
        for name, data in [('plan', plan), ('shards', shards), ('summary', summary), ('completed', summary)]:
            BASE.atomic_json(out / (name + '.json'), data)
        (out / 'episodes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        for i, report in completion_reports(plan, shards).items():
            directory = out / 'workers' / f'worker_{i}'
            directory.mkdir(parents=True)
            BASE.atomic_json(directory / 'completed.json', report)
        return out

    def test_complete_layout_requires_requested_count_and_every_worker_receipt(self):
        for count in (1, 2, 4, 8):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out = self.write_complete(root, count)
                accepted = queue.evaluation_acceptance(root, 0, [], workers_per_gpu=count)
                self.assertTrue(accepted['passed'], accepted['reasons'])
                mismatch = 2 if count == 1 else 1
                self.assertFalse(queue.evaluation_acceptance(root, 0, [], workers_per_gpu=mismatch)['passed'])
                last = 4 * count - 1
                receipt = out / 'workers' / f'worker_{last}' / 'completed.json'
                report = json.loads(receipt.read_bytes())
                report['worker_index'] = 0
                BASE.atomic_json(receipt, report)
                self.assertIn(f'parallel_worker_result_mismatch:{last}',
                              queue.evaluation_acceptance(root, 0, [], workers_per_gpu=count)['reasons'])

    def test_completion_from_an_unassigned_worker_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = self.write_complete(root, 2)
            extra = out / 'workers' / 'worker_8'
            extra.mkdir()
            BASE.atomic_json(extra / 'completed.json', {})
            result = queue.evaluation_acceptance(root, 0, [], workers_per_gpu=2)
            self.assertFalse(result['passed'])


if __name__ == '__main__':
    unittest.main()
