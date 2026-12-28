import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch

from accerl.adapters.pi05.backend import Factory
from accerl.envs.libero import make_env
from accerl.runtime.trainer import TrainerActor


def old_module(name):
    path = args.reference_repo / "src/adapters/pi05" / (name + ".py")
    spec = importlib.util.spec_from_file_location("reference_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class CaptureEngine:
    def is_gradient_accumulation_boundary(self): return True
    def backward(self, loss): loss.backward()
    def step(self): pass


def run(actor, policy, batch, options):
    trainer = object.__new__(actor.__ray_metadata__.modified_class)
    trainer.policy = policy
    trainer.base_model = policy.model
    trainer.model = CaptureEngine()
    trainer.global_step = trainer.policy_version = 0
    trainer.train_batch_size = 2
    trainer._update_learning_rates = lambda: {}
    for key, value in options.items():
        setattr(trainer, key, value)
    np.random.seed(23)
    torch.manual_seed(23)
    return trainer._train_super_batch(batch)


parser = argparse.ArgumentParser(description="Compare the pre-split and generic trainers on identical real LIBERO paths.")
parser.add_argument("--reference-repo", type=Path, required=True, help="Snapshot containing the original pi05 runner and policy.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--assets-dir", type=Path, required=True)
parser.add_argument("--libero-repo-dir", required=True)
args = parser.parse_args()
torch.manual_seed(17)
previous = old_module("runner")
old_policy_cls = old_module("policy").Pi05Policy
model_args = dict(checkpoint_path=args.checkpoint,
                  assets_dir=str(args.assets_dir),
                  reference_dir=str(args.assets_dir / "physical-intelligence/libero"),
                  libero_repo_dir=args.libero_repo_dir, checkpoint_uses_extra_delta_transform=False,
                  action_chunk_steps=10, trainable_scope="action_expert_and_heads")
loss_options = dict(clip_eps=.2, log_ratio_clip=20., path_logprob_reduce="sum", value_coef=.5, entropy_coef=.001, kl_coef=.01)
options = dict(model=model_args, loss=loss_options)
policy = Factory().build_policy(options, "trainer", "cuda")
policy.model.eval()
io = Factory().build_io(options)
env, prompt = make_env(model_args["libero_repo_dir"], seed=0, cycle_init_states=True)
try:
    observations = [io.encode(env.reset(), prompt) for _ in range(2)]
finally:
    env.close()
samples = policy.sample(observations)
payload = {key: np.stack([sample.policy_data[key] for sample in samples]) for key in samples[0].policy_data}
common = dict(observations=observations, advantages=np.array([-.2, .9], dtype=np.float32),
              returns=np.array([.1, .7], dtype=np.float32), policy_versions=np.zeros(2), insert_times_ms=np.zeros(2))
baseline = object.__new__(old_policy_cls)
baseline.__dict__.update(policy.__dict__)
first = run(previous.TrainerActor, baseline, dict(common, **payload), loss_options)
reference = {name: param.grad.detach().cpu() for name, param in policy.model.named_parameters() if param.grad is not None}
policy.model.zero_grad(set_to_none=True)
second = run(TrainerActor, policy, dict(common, policy_data=payload), loss_options)
loss_keys = [key for key in first if key.startswith(("loss/", "policy/"))]
loss_diff = max(abs(first[key] - second[key]) for key in loss_keys)
assert np.isfinite(loss_diff) and loss_diff < 1e-6, (first, second)
current = {name: param.grad for name, param in policy.model.named_parameters() if param.grad is not None}
assert reference.keys() == current.keys() and reference
max_diff = 0.
nonzero = 0
for name, expected in reference.items():
    actual = current[name].detach().cpu()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5, msg=name)
    max_diff = max(max_diff, (actual.float() - expected.float()).abs().max().item())
    nonzero += bool(torch.count_nonzero(actual))
assert nonzero
print(json.dumps(dict(old_total=first["loss/total"], new_total=second["loss/total"], max_metric_delta=loss_diff,
                      max_gradient_delta=max_diff, gradient_tensors=len(reference), nonzero_tensors=nonzero)), flush=True)
