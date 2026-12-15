"""Exercise the original 300 paired cases without running a model."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch, Mock

from weaver_run.reference_site import unified_spatial_eval as ev
from weaver_run.reference_site import spatial_eval_lanes as lanes
from frozen_policy_eval import digest, make_plan


def panel():
    desc = [dict(name=k, sha256='0'*64, metadata={}, path='template') for k in ('baseline', 'final')]
    cases = make_plan(desc, benchmark='libero_spatial', all_spatial_tasks=True)['cases']
    all_rows = [dict(c, initial_state_hash=digest([c['task_id'], c['initial_state_id']])) for c in cases]
    return {i: all_rows[i::4] for i in range(4)}


def worker(i, lane, parent, pid, width=2):
    cases, hashes, descriptor = lanes.split(*parent, lane, width)
    gpu = ev.site.GPU_UUIDS[i]
    return dict(complete=True, gpu=gpu, identity=dict(shard_index=i, num_shards=4, inference_batch_size=1,
                first_action_trace_version=1, eval_backend=dict(profile="no_cudnn_sdp", cudnn_sdp=False),
                lane=descriptor, cases_sha256=digest(cases), paired_state_hashes_sha256=digest(hashes),
                weights_sha256='w', policy_step=7),
                renderer=dict(pid=pid, worker=lanes.worker_name(i,lane), backend='egl',
                              cuda_visible_devices=gpu, requested=dict(uuid=gpu, pci='a', physical_gpu=str(i+4)),
                              actual=dict(pci='a')),
                load_audit=dict(weights_sha256='w', policy_step=7),
                trace_sessions=[dict(first_row=0, model_sha256='x')],
                rows=[dict(c, first_action=dict(model_sha256='x'), initial_state_hash=hashes[c['pair_id']],
                           success=c['mode']=='greedy', reset_env_steps=10) for c in cases])


class LaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = panel()
        cls.parents = lanes.original_shards(cls.reference, ev.TASKS)

    def test_pair_ownership_and_roundtrip(self):
        counts = []
        for i, parent in enumerate(self.parents):
            docs = [worker(i, lane, parent, lane+11) for lane in range(2)]
            counts.append([len(d['rows']) for d in docs])
            for doc in docs:
                ids = [(r['task_id'],r['initial_state_id']) for r in doc['rows']]
                self.assertEqual(len(set(ids))*2, len(ids))
            full = lanes.combine(i, ev.site.GPU_UUIDS[i], *parent, docs, [11,12])
            self.assertEqual([r['pair_id'] for r in full['rows']], [c['pair_id'] for c in parent[0]])
            self.assertEqual(full['identity']['cases_sha256'], digest(parent[0]))
            self.assertEqual(len(full['workers']), 2)
        self.assertEqual(counts, [[38,36],[38,38],[38,38],[38,36]])

    def test_reject_swaps_reuse_and_missing_observations(self):
        parent = self.parents[0]
        basic = [worker(0, lane, parent, lane+11) for lane in range(2)]
        def check(docs, pids=(11,12)):
            with self.assertRaises(ValueError):
                lanes.combine(0, ev.site.GPU_UUIDS[0], *parent, docs, pids)
        check(basic[::-1])
        check(basic, [11,11])
        check([basic[0],basic[0]])
        docs = copy.deepcopy(basic)
        docs[0]['rows'][1], docs[1]['rows'][1] = docs[1]['rows'][1], docs[0]['rows'][1]
        check(docs)
        for mutate in (lambda x: x['renderer']['actual'].update(pci='b'),
                       lambda x: x['rows'].pop(),
                       lambda x: x['identity']['lane'].update(parent_states='bad'),
                       lambda x: x['load_audit'].update(weights_sha256='other'),
                       lambda x: x['identity']['eval_backend'].update(cudnn_sdp=True),
                       lambda x: x.update(gpu=ev.site.GPU_UUIDS[2]),
                       lambda x: x['rows'][0].update(env_seed=0)):
            docs = copy.deepcopy(basic)
            mutate(docs[1])
            check(docs)

    def test_wider_reassembly_and_out_of_range_lanes(self):
        for width in (4, 6):
            ev.check_workers([dict(kind='accerl')],width,'no_cudnn_sdp',True)
            for i,parent in enumerate(self.parents):
                ids = list(range(10, 10+width))
                docs = [worker(i,j,parent,ids[j],width) for j in range(width)]
                full = lanes.combine(i,ev.site.GPU_UUIDS[i],*parent,docs,ids)
                self.assertEqual(full['identity']['eval_workers_per_gpu'],width)
                self.assertEqual([r['pair_id'] for r in full['rows']], [r['pair_id'] for r in parent[0]])
                with self.assertRaises(ValueError):
                    lanes.split(*parent,width,width)
                with self.assertRaises(ValueError):
                    lanes.combine(i,ev.site.GPU_UUIDS[i],*parent,docs[:2],ids[:2])
                with self.assertRaises(ValueError):
                    lanes.split(*parent,1,3)

    def test_cross_width_comparison_checks_full_action_hash_even_with_constant_score(self):
        from weaver_run.reference_site.compare_spatial_workers import compare_card
        parent = self.parents[0]
        gpu = ev.site.GPU_UUIDS[0]
        docs = [worker(0, lane, parent, lane+11) for lane in range(2)]
        for doc in docs:
            doc['identity']['engine'] = dict(package=__file__)
            for row in doc['rows']:
                row['first_action'].update(dict.fromkeys(('qpos','qvel','raw_rgb','full_image','state',
                    'pixel_values','input_ids','attention_mask','logits','tokens','actions'), 'fingerprint'))
                row.update(action_chunks=1, action_tokens_sha256='a', steps=8,
                           termination='done',episode_return=1.)
        dual = lanes.combine(0, gpu, *parent, docs, [11,12])
        single = copy.deepcopy(dual)
        single['identity'].pop('eval_workers_per_gpu')
        single.update(renderer=docs[0]['renderer'],trace_sessions=docs[0]['trace_sessions'])
        self.assertEqual(compare_card(0, gpu, *parent, single, dual)['affected'], 0)
        dual['rows'][3]['action_tokens_sha256'] = 'b'
        result = compare_card(0, gpu, *parent, single, dual)
        self.assertEqual(result['mismatches'], dict(action_tokens_sha256=1))
        self.assertEqual(result['affected'], 1)

    def test_unified_host_all_eight_commands_keep_original_device_and_use_separate_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root/'stage1c/weaver-libero-config'
            config.mkdir(parents=True)
            (config/'config.yaml').write_text('a: b')
            def fake(commands, deadline):
                self.assertEqual(len(commands),8)
                workers = {}
                directories = set()
                for (i,lane), (cmd, env, path) in commands.items():
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], ev.site.GPU_UUIDS[i])
                    self.assertEqual(env["ACCERL_RENDER_WORKER"], path.parent.name)
                    self.assertEqual(Path(env["ACCERL_EXPERIMENT_ROOT"]), path.parent)
                    self.assertEqual(cmd[cmd.index('--shard-index')+1], str(i))
                    self.assertEqual(cmd[cmd.index('--shard-lane')+1], str(lane))
                    self.assertEqual(cmd[cmd.index('--lane-count')+1], '2')
                    self.assertEqual(cmd[cmd.index('--num-shards')+1], '4')
                    self.assertEqual(cmd[cmd.index('--eval-profile')+1], 'no_cudnn_sdp')
                    self.assertIn('--trace-first-action',cmd)
                    self.assertNotIn('CUBLAS_WORKSPACE_CONFIG',env)
                    directories.add(env["__GL_SHADER_DISK_CACHE_PATH"])
                    pid = 10*lane+i+20
                    path.write_text(json.dumps(worker(i,lane,self.parents[i],pid)))
                    workers[i,lane] = pid
                self.assertEqual(len(directories), 8)
                return workers
            with patch.object(ev.site, 'STAGE1C_ROOT', root/'stage1c'), patch.object(
                    ev.site,'_isolated_engine_path',return_value='mock'), patch.object(
                    ev.site,'_stage1c_reference',return_value=self.reference), patch.object(
                    lanes,'supervise', side_effect=fake):
                summary = ev.site._run_weaver_public_p0_host(root, suite337=True, task_ids=ev.TASKS,
                    trace_first_action=True, eval_profile='no_cudnn_sdp', eval_workers_per_gpu=2,
                    weights=root/'dummy', policy_step=7)
                self.assertEqual(summary['evaluator_processes'],8)
                self.assertEqual(summary['total_episodes'],300)
                self.assertEqual(summary['by_mode']['greedy']['successes'],150)
                self.assertEqual(len(summary['load_audits']),4)
                self.assertEqual(summary['shard_count'],4)

    def test_only_stop_our_other_child_after_failure(self):
        a,b = Mock(),Mock()
        a.poll.return_value=None
        b.poll.return_value=1
        b.args=['failed']
        with patch.object(lanes.subprocess,'Popen',side_effect=[a,b]), self.assertRaises(subprocess.CalledProcessError):
            lanes.supervise({0:(['one'],{},None),1:(['two'],{},None)},time.time()+5)
        a.terminate.assert_called_once()
        b.terminate.assert_not_called()
        a.wait.assert_called_once()
        b.wait.assert_called_once()

    def test_tuned_worker_count_is_scoped_and_pinned_at_submission(self):
        arms = [dict(name='a41',kind='accerl')]
        for profile, trace, explicit, expected in [
                (None, True, None, 1), ('native', True, None, 1),
                ('no_cudnn_sdp', False, None, 1), ('no_cudnn_sdp', True, None, 6),
                ('no_cudnn_sdp', True, 1, 1), ('no_cudnn_sdp', True, 2, 2)]:
            self.assertEqual(ev.select_workers(arms,explicit,profile,trace),expected)
        self.assertEqual(ev.select_workers(arms+[dict(kind='rlinf')],None,'no_cudnn_sdp',True),1)
        with tempfile.TemporaryDirectory() as tmp:
            cli=Mock(EXPERIMENTS=Path(tmp),PYTHON='python')
            cli.lookup.return_value=None
            cli.revision.return_value=cli.published.return_value='e'*40
            cli.prepare_runtime.return_value=Path(tmp)
            with patch.object(ev,'parse_arms',return_value=arms), patch.object(
                    ev,'check_only',return_value=dict(p0_base_parity={})):
                opts=dict(arms_arg='a41=accerl:test',eval_profile='no_cudnn_sdp',trace_first_action=True)
                dry=ev.submit(cli,'profile',check_only_mode=True,**opts)
                result=ev.submit(cli,'profile',**opts)
            self.assertEqual(dry['eval_workers_per_gpu'],6)
            self.assertEqual(result['eval_workers_per_gpu'],6)
            self.assertEqual(cli.create.call_args.args[0]['argv'][-2:],['--eval-workers-per-gpu','6'])

    def test_admission_and_submit(self):
        arms=[dict(name='a41',kind='accerl')]
        for width, profile, trace in [(3,'native',False),(True,None,True),(2,None,True),
                                      (2,'native',True),(2,'no_cudnn_sdp',False)]:
            with self.assertRaises(ValueError):
                ev.check_workers(arms,width,profile,trace)
        with tempfile.TemporaryDirectory() as tmp:
            cli=Mock(EXPERIMENTS=Path(tmp),PYTHON='python')
            cli.lookup.return_value=None
            cli.revision.return_value=cli.published.return_value='a'*40
            cli.prepare_runtime.return_value=Path(tmp)
            with patch.object(ev,'parse_arms',return_value=arms), patch.object(
                    ev,'check_only',return_value=dict(p0_base_parity={})):
                result=ev.submit(cli,'pair',arms_arg='a41=accerl:test',eval_profile='no_cudnn_sdp',
                                 eval_workers_per_gpu=2,trace_first_action=True)
            self.assertEqual(result['eval_workers_per_gpu'],2)
            self.assertEqual(cli.create.call_args.args[0]['argv'][-2:],['--eval-workers-per-gpu','2'])

