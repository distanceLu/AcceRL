import json
import sys
from types import ModuleType, SimpleNamespace

import torch

from accerl.cli import eval as eval_cli
from accerl.cli import train as train_cli
from accerl.runtime import launcher


def test_external_backend_config_and_checkpoint(tmp_path, monkeypatch):
    module = ModuleType("independent_test_backend")
    loaded = {}

    class Policy:
        model = torch.nn.Linear(1, 1)
        def load_weights(self, state, *, full=False):
            loaded.update(state)

    class Factory:
        def add_arguments(self, parser):
            parser.add_argument("--width", required=True, type=int)
        def options(self, args):
            return {"width": args.width}
        def build_policy(self, options, role, device):
            assert options == {"width": 3} and role == "eval" and device == "cpu"
            return Policy()
        def build_io(self, options):
            return options["width"]

    module.Factory = Factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    factory = module.__name__ + ":Factory"
    config = tmp_path / "experiment.toml"
    config.write_text(f'factory = "{factory}"\n[defaults]\nwidth = 2\nlibero_repo_dir = "."\n')
    selected = []
    monkeypatch.setattr(launcher, "main", lambda args, spec: selected.append(spec))
    train_cli.main(["--config", str(config), "--width", "3"])
    spec, = selected
    assert spec.options == {"width": 3}
    checkpoint = tmp_path / "step-00000001-trainable.pt"
    torch.save({"logits": torch.tensor(1)}, checkpoint)
    (tmp_path / "step-00000001.json").write_text(json.dumps({"factory": factory, "options": spec.options}))
    io, policy = eval_cli.load_policy(SimpleNamespace(config=config, device="cpu"), "accerl", {"accerl": checkpoint})
    assert io == 3 and not policy.model.training and loaded["logits"].item() == 1

    args = SimpleNamespace(config=config, device="cpu", models=["accerl"], accerl_ckpt=checkpoint,
                           output_dir=tmp_path / "eval", task_ids=[0])
    monkeypatch.setattr(eval_cli, "parse_args", lambda: args)
    monkeypatch.setattr(eval_cli, "evaluate_task", lambda *args: iter([{"success": False, "env_steps": 3}]))
    eval_cli.main()
    results, = args.output_dir.glob("*/results.json")
    summary, = json.loads(results.read_text())
    assert summary["episodes"] == 1 and summary["mean_env_steps"] == 3
