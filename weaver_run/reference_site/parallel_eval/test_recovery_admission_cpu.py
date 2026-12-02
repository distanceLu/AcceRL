"""A new reservation can replay only the original failed evaluation's evidence."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import parallel_eval as coordinator
import recovery_admission as recovery
from test_parallel_contract_cpu import BASE, checkpoints


class RecoveryAdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.master = root/'old'
        self.output = root/'recovery'/'policy_eval'
        original = self.master/'policy_eval'
        original.mkdir(parents=True)
        self.args = SimpleNamespace(master=self.master, output_root=self.output, plan=original/'plan.json',
                                    recovery_parent_job_id='old-job', training_commit='a'*40, resume=False,
                                    reference_source=None, baseline_checkpoint=None, final_checkpoint=None,
                                    run_id='cpu_contract_run')
        ck = checkpoints()
        for record, subdir in zip(ck, ('checkpoints_initial','checkpoints')):
            path = self.master/'formal_v3/training'/subdir/'latest_weights.pt'
            path.parent.mkdir(parents=True)
            path.touch()
            record['path'] = str(path)
        self.plan = BASE.make_plan(ck)
        BASE.atomic_json(self.args.plan, self.plan)
        self.shards = coordinator.make_shards(self.plan, workers_per_gpu=2)
        self.parent = dict(job_id='old-job',run_id=self.args.run_id,state='failed',all_owned_exited=True,
                           training_acceptance={'passed':True},evaluation_acceptance={'passed':False})
        self.started = dict(queue_job_id='old-job',run_id=self.args.run_id,git_commit=self.args.training_commit,
                            run_token='original-token', plan_sha256=self.plan['sha256'],shards_sha256=self.shards['sha256'])
        self.failed = dict(self.started,complete=False,cleanup={'errors':[],'survivors':[]},
                           checkpoint_sha256={c['name']:c['sha256'] for c in ck})
        queue_owner = dict(pid=2,ppid=1,uid=1004,birth_ticks=18)
        self.rows = {'old-job':{'state':'failed'},'new-job':{'state':'running','identity_json':json.dumps(queue_owner)}}
        self.adapter = Mock()
        self.adapter.proc_identity.side_effect = {100:dict(pid=100,ppid=2), 2:queue_owner}.get
        self.adapter.same_process.side_effect = lambda a,b: a == b
        self.adapter.read_json.side_effect = lambda p: {'queue_receipt.json':self.parent, 'started.json':self.started,
                                                        'completed.json':self.failed}[p.name]
        self.adapter.marked_children.return_value = []
        env = patch.dict(os.environ, {'EXPERIMENT_QUEUE_JOB_ID':'new-job'})
        env.start()
        self.addCleanup(env.stop)

    def test_parent_requires_live_new_reservation_ancestry_and_quiet_failed_parent(self):
        with patch.object(os, 'getpid', return_value=100):
            self.assertEqual(recovery.verify_parent(self.args,self.adapter,self.rows), (self.started,self.failed))
            self.rows['new-job']['identity_json'] = json.dumps(dict(pid=3,uid=1004,birth_ticks=31))
            with self.assertRaisesRegex(ValueError, 'does not belong'):
                recovery.verify_parent(self.args,self.adapter,self.rows)
            self.rows['new-job']['identity_json'] = json.dumps(self.adapter.proc_identity(2))
            self.adapter.marked_children.return_value = [{'pid':98}]
            with self.assertRaisesRegex(ValueError, 'still alive'):
                recovery.verify_parent(self.args,self.adapter,self.rows)
            self.adapter.marked_children.return_value = []
            self.failed['cleanup']['survivors'] = [98]
            with self.assertRaisesRegex(ValueError, 'receipts disagree'):
                recovery.verify_parent(self.args,self.adapter,self.rows)

    def test_paths_and_protocol_bind_both_original_snapshots_and_width(self):
        recovery.check_paths(self.args)
        receipts = (self.started,self.failed)
        recovery.check_protocol(self.master,self.plan,self.shards,receipts)
        with self.assertRaisesRegex(ValueError,'fingerprints'):
            recovery.check_protocol(self.master,self.plan,coordinator.make_shards(self.plan),receipts)
        altered = copy.deepcopy(self.plan)
        altered['checkpoints'][1]['sha256'] = 'f'*64
        with self.assertRaisesRegex(ValueError,'fingerprints'):
            recovery.check_protocol(self.master,altered,self.shards,receipts)
        self.args.output_root = self.master/'policy_eval'
        with self.assertRaisesRegex(ValueError,'separate sibling'):
            recovery.check_paths(self.args)

    def test_cli_writes_only_new_execution_identity_and_passes_separate_queue_and_commits(self):
        new_commit = 'b'*40
        argv = ['--master',str(self.master),'--output-root',str(self.output),'--plan',str(self.args.plan),
                '--source',str(HERE),'--queue-wrapper',str(HERE),'--run-id',self.args.run_id,
                '--git-commit',new_commit,'--workers-per-gpu','2','--recovery-parent-job-id','old-job']
        with self.assertRaisesRegex(ValueError,'both recovery parent'):
            coordinator.main(argv)
        parent_evidence = self.args.plan.read_bytes()
        outcome = dict(complete=True, completed_episode_records=self.plan['expected_episode_records'],errors=[])
        with patch.object(coordinator,'load_base',return_value=BASE), \
                patch.object(coordinator,'load_adapter',return_value=self.adapter), \
                patch.object(coordinator,'stopped_admission',return_value={}) as admit, \
                patch.object(recovery,'original_receipts',return_value=(self.started,self.failed)), \
                patch.object(coordinator,'run_workers',return_value=outcome) as launch:
            self.assertEqual(coordinator.main(argv+['--training-commit',self.args.training_commit]), 0)
        self.assertEqual(admit.call_args.args[4], self.args.training_commit)
        self.assertEqual(admit.call_args.kwargs['training_job_id'],'old-job')
        execution = json.loads((self.output/'started.json').read_bytes())
        self.assertEqual((execution['queue_job_id'],execution['training_queue_job_id']),('new-job','old-job'))
        self.assertEqual((execution['git_commit'],execution['training_git_commit']),(new_commit,self.args.training_commit))
        self.assertEqual(execution['original_eval_run_token'], 'original-token')
        self.assertEqual(launch.call_args.args[6]['ACCERL_EXPERIMENT_ROOT'],str(self.output.parent))
        self.assertEqual(self.args.plan.read_bytes(),parent_evidence)


if __name__ == '__main__':
    unittest.main()
