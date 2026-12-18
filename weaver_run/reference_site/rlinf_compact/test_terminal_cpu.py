"""The contraction is only valid for a headless model inside seeded rollout."""
from types import SimpleNamespace as NS
import unittest
import torch
from . import terminal


def worker():
    class Mock:
        _weaver_rollout_seed=401
        model_cfg=NS(model_type='openvla_oft',implement_version='rlinf',add_value_head=False,
                     action_dim=7,num_action_chunks=8)
        cfg=NS(algorithm=NS(adv_type='grpo',loss_type='actor'),critic=NS(use_critic_model=False),
               env=NS(train=NS(auto_reset=False,ignore_terminations=False,task_suite_name='libero_spatial')))
        hf_model=type('OpenVLAOFTForRLActionPrediction',(),dict(training=False,__module__=terminal.MODEL))()
        enable_opd=env_decoupled_mode=enable_rlt=enable_dagger=enable_prefix=only_eval=False
        value_only_bootstrap=batch_bootstrap_inference=False
        prefix_runtime=rlt_feature_model=expert_model=None
        _weaver_draws=dict(step=8,unkeyed=0)
        val=0
        calls=0

        def _infer_env_batch_size(self,obs):return len(obs['main_images'])
        def _predict_bootstrap(self,env_obs,policy_kwargs=None):
            self.calls+=1
            if self._weaver_draws is not None:self._weaver_draws['unkeyed']+=1
            return {'prev_values':torch.full((len(env_obs['main_images']),1),self.val,dtype=torch.float32),
                    'forward_inputs':{'large_tensor':'unused'}}
    terminal.install(Mock,401)
    return Mock()


OBS=dict(main_images=[None]*16)
class TerminalTests(unittest.TestCase):
    def test_probes_are_real_and_independent(self):
        w=worker()
        def run():return w._predict_bootstrap(OBS,{})
        first=run()
        self.assertIn('forward_inputs',first)
        first['prev_values'][0]=2
        second=run()
        self.assertEqual(set(second),{'prev_values'})
        self.assertEqual(second['prev_values'].dtype,torch.float32)
        self.assertFalse(bool(second['prev_values'].any()))
        second['prev_values'][1]=3
        for _ in range(126):self.assertFalse(bool(run()['prev_values'].any()))
        self.assertEqual(w.calls,1)
        run()
        self.assertEqual(w.calls,2)
        self.assertEqual(w._weaver_draws['terminal']['skipped'],127)
        self.assertEqual(terminal.verify(w._weaver_draws)['requests'],129)
        w._weaver_draws['unkeyed']+=1
        with self.assertRaises(ValueError):terminal.verify(w._weaver_draws)

    def test_different_round_requires_new_real_forward(self):
        w=worker()
        for step in (8,9):
            w._weaver_draws=dict(step=step,unkeyed=0)
            for _ in range(3):w._predict_bootstrap(OBS)
            self.assertEqual(w._weaver_draws['terminal']['skipped'],2)
        self.assertEqual(w.calls,2)

    def test_nonzero_rejected(self):
        w=worker()
        w.val=1
        with self.assertRaises(ValueError):w._predict_bootstrap(OBS)

    def test_eval_and_incompatible_paths_keep_original(self):
        for attr,value in [('only_eval',True),('prefix_runtime',object()),('enable_dagger',True),
                           ('batch_bootstrap_inference',True),('enable_rlt',True),('_weaver_draws',None),
                           ('_weaver_rollout_seed',402),('expert_model',object()),
                           ('enable_opd',True),('env_decoupled_mode',True)]:
            w=worker()
            setattr(w,attr,value)
            for _ in range(2):w._predict_bootstrap(OBS)
            self.assertEqual(w.calls,2)
        for which in range(5):
            w=worker()
            if which==0:w.hf_model.value_head=object()
            if which==1:w.cfg.algorithm.adv_type='gae'
            if which==2:w.cfg.critic.use_critic_model=True
            if which==3:w.model_cfg.add_value_head=True
            if which==4:w.cfg.env.train.auto_reset=True
            for _ in range(2):w._predict_bootstrap(OBS)
            self.assertEqual(w.calls,2)

    def test_wrong_width_and_no_seed_not_silently_contracted(self):
        w=worker()
        for _ in range(2):w._predict_bootstrap(dict(main_images=[None]*3))
        self.assertEqual(w.calls,2)
        with self.assertRaises(ValueError):terminal.install(type('Policy',(),{}),401)
