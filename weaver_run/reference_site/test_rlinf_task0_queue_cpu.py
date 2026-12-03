import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock


RLINF_SHA = 'b' * 40


class Task0QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cli = cli = Mock()
        cli.HOME = Path(tmp.name).resolve()
        cli.EXPERIMENTS = cli.HOME / 'experiments'
        cli.EXPERIMENTS.mkdir()
        cli.CHECKOUT = cli.HOME / 'code'
        cli.QUEUE = cli.HOME / 'queue'
        cli.PYTHON = '/usr/bin/python3'
        cli.LABEL = re.compile(r'[a-z0-9][a-z0-9_-]{0,39}\Z')
        cli.require.side_effect = self.require
        cli.lookup.return_value = None
        cli.published.return_value = 'a' * 40
        cli.queue_rows.return_value = [{'id': 'running-141'}]
        cli.cpu.return_value = json.dumps(dict(valid=True, cuda_initialized=False, rlinf_git_commit=RLINF_SHA))
        cli.json_write.side_effect = lambda p, data: p.write_text(json.dumps(data))
        cli.create.side_effect = lambda job, queue: dict(job, id='next', position=142, state='queued')

    @staticmethod
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def submit(self, check_only=False):
        from weaver_run.reference_site.rlinf_task0_queue import submit
        return submit(self.cli, 'task0', rlinf_commit=RLINF_SHA, check_only=check_only)

    def test_cpu_check_does_not_reserve_or_create_output(self):
        result = self.submit(check_only=True)
        self.assertEqual(result['state'], 'checked')
        self.assertFalse((self.cli.EXPERIMENTS / 'task0').exists())
        self.cli.create.assert_not_called()
        self.assertIn('--check-only', self.cli.cpu.call_args.args[0])

    def test_enqueue_behind_running_job_and_recover_lost_receipt(self):
        result = self.submit()
        root = self.cli.EXPERIMENTS / 'task0'
        record = json.loads((root / 'experiment.json').read_text())
        job = record['job']
        self.assertEqual(result['waiting_behind'], ['running-141'])
        self.assertEqual(record['git_commit'], 'a' * 40)
        self.assertEqual(record['rlinf_git_commit'], RLINF_SHA)
        self.assertEqual(job['argv'][:3], [self.cli.PYTHON, '-I', '-B'])
        self.assertEqual(job['argv'][-2:], ['--output', str(root)])
        self.assertEqual((job['manual'], job['timeout_seconds']), (False, 43200))
        self.assertNotIn('.git-runtime', job['cwd'])
        self.cli.ready.assert_not_called()
        (root / 'submission.json').unlink()
        db_row = dict(job, id='next', position=142, state='running')
        db_row['argv_json'] = json.dumps(db_row.pop('argv'))
        self.cli.lookup.return_value = db_row
        self.assertEqual(self.submit()['state'], 'running')
        self.assertEqual(json.loads((root / 'submission.json').read_text())['job_id'], 'next')
        self.cli.create.assert_called_once()

    def test_failed_preflight_does_not_consume_the_label(self):
        self.cli.cpu.return_value = json.dumps(dict(valid=True, cuda_initialized=False, rlinf_git_commit='wrong'))
        with self.assertRaises(ValueError):
            self.submit()
        self.assertFalse((self.cli.EXPERIMENTS / 'task0').exists())
        self.cli.create.assert_not_called()
        self.cli.cpu.return_value = json.dumps(dict(valid=True, cuda_initialized=False, rlinf_git_commit=RLINF_SHA))
        self.assertEqual(self.submit()['job_id'], 'next')

    def test_retry_when_queue_creation_failed_before_commit(self):
        create = self.cli.create.side_effect
        self.cli.create.side_effect = RuntimeError('queue unavailable')
        with self.assertRaisesRegex(RuntimeError, 'queue unavailable'):
            self.submit()
        self.cli.create.side_effect = create
        self.assertEqual(self.submit()['job_id'], 'next')

    def test_foreign_output_directory_is_preserved(self):
        root = self.cli.EXPERIMENTS / 'task0'
        root.mkdir()
        original = '{"profile":"restore"}'
        (root / 'experiment.json').write_text(original)
        with self.assertRaises(ValueError):
            self.submit()
        self.assertEqual((root / 'experiment.json').read_text(), original)
        self.cli.create.assert_not_called()

    def test_real_dispatcher_keeps_prior_claim_and_admits_one_successor(self):
        from weaver_run.reference_site.dispatcher.store import QueueStore
        cli = self.cli
        store = QueueStore(cli.QUEUE, allowed_cwd_root=cli.HOME)
        active = store.create('previous', ['/bin/true'], str(cli.HOME), 60, submission_id='previous')
        self.assertEqual(store.claim_next()['id'], active['id'])

        def read_rows(sql, args=()):
            with store.connect() as con:
                return [dict(row) for row in con.execute(sql, args)]

        def lookup(sid):
            rows = read_rows('select * from jobs where submission_id=?', (sid,))
            return rows[0] if rows else None

        cli.queue_rows.side_effect = read_rows
        cli.lookup.side_effect = lookup
        cli.create.side_effect = lambda job, queue: store.create(**job)
        result = self.submit()
        self.assertEqual((result['position'], result['state']), (2, 'queued'))
        self.assertEqual(result['waiting_behind'], [active['id']])
        self.assertIsNone(store.claim_next())
        self.assertEqual(self.submit()['job_id'], result['job_id'])
        self.assertEqual(len(store.list()), 2)
