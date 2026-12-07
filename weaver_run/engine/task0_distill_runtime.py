"""Native single-task Spatial policy and EGL rollouts used by the distillation probe."""
import copy
import os
from pathlib import Path
import random
import time

from weaver_run.engine import frozen_policy_eval as frozen


def bind_rank_egl(rank):
    """Select from the *inherited* four-card lease before any CUDA/renderer import."""
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if (int(os.environ["LOCAL_WORLD_SIZE"]) != 4 or int(os.environ["WORLD_SIZE"]) != 4
            or not 0 <= rank < 4 or len(devices) != 4 or len(set(devices)) != 4):
        raise ValueError("Expected one local worker per GPU in the four-card lease")
    dev = devices[rank].strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = dev
    os.environ["ACCERL_EVAL_RENDER_BACKEND"] = "egl"
    uuid = frozen.verify_single_gpu()
    # The historical observation transform uses TensorFlow on CPU. It must
    # not reserve the card before the two BF16 PyTorch policies are loaded.
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    if tf.config.get_visible_devices("GPU"):
        raise RuntimeError("TensorFlow image preprocessing still exposes GPU memory")
    return uuid


def verify_recipes(student, teacher):
    a, b = student["metadata"], teacher["metadata"]
    if (student["sha256"] == teacher["sha256"] or a["args"] != b["args"]
            or a["trainable_names_sha256"] != b["trainable_names_sha256"]
            or a["args"]["benchmark"] != "libero_spatial"):
        raise ValueError("Distillation requires distinct Task 0 snapshots of the same policy recipe")


def vision_parameters(names):
    return {name for name in names if "vision_backbone" in name.split(".")}


def student_parameters(saved_names, use_proprio, *, freeze_student_vision=False):
    names = {name for name in saved_names if not name.startswith(("value_head.", "attn_pool."))
             and (use_proprio or not name.startswith("proprio_projector."))}
    if freeze_student_vision:
        visual = vision_parameters(names)
        if not visual or not names - visual:
            raise ValueError("Expected both vision_backbone and nonvisual actor parameters in the checkpoint")
        names -= visual
    return names


def apply_chunk(env, actions):
    if not len(actions):
        raise ValueError("Student emitted an empty action chunk")
    for n, action in enumerate(actions, 1):
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return obs, n, bool(info.get("is_success", False))
    return obs, n, None


def verify_pool(pool, saved):
    # All four archived Task 0 evaluation shards agree on this official pool.
    # Historical P0 snapshots predate population of metadata.initial_state_queue.pool.
    if (pool["count"] != 50 or pool["shape"] != [50, 92]
            or pool["sha256"] != "d6c90cf807e9ed78cab49de59fe56ade565b000e0c1dbd7d85e0b7d8a448204e"
            or saved is not None and any(pool[k] != saved[k] for k in ("count", "shape", "sha256"))):
        raise ValueError("Unexpected LIBERO-Spatial Task 0 state pool")


def open_env(payload):
    from environment_rendering import verify_environment_renderer
    from initial_state_env import initial_state_pool_metadata
    from rl.libero_env import LiberoEnvWrapper
    from spatial_action_comparison import mapped_engine

    env = LiberoEnvWrapper(benchmark_name="libero_spatial", task_id=0, image_size=224, render_mode="rgb_array")
    try:
        renderer = verify_environment_renderer()
        physics = mapped_engine()
        pool = initial_state_pool_metadata(env)
        expected = payload["manifest"]["metadata"]["initial_state_queue"]["pool"]
        verify_pool(pool, expected)
        if env.max_episode_steps != 220 or env.num_steps_wait != 10:
            raise ValueError("Spatial Task 0 initial states or episode protocol differ from checkpoint")
        return env, dict(renderer=renderer, physics=physics, initial_state_pool=pool)
    except BaseException:
        env.close()
        raise


class Task0Runtime:
    def __init__(self, student_path, teacher_path, *, rank, world_size, seed, deadline, freeze_student_vision=False,
                 reuse_student_vision=False, reuse_teacher_vision=False):
        import torch

        self.deadline = deadline
        if reuse_student_vision and not freeze_student_vision:
            raise ValueError("Feature reuse requires a frozen student vision backbone")
        if reuse_teacher_vision and not reuse_student_vision:
            raise ValueError("Teacher feature reuse requires student feature reuse")
        self.reuse_student_vision = reuse_student_vision
        self.reuse_teacher_vision = reuse_teacher_vision
        self.payload, student = frozen.load_snapshot(student_path, deadline)
        teacher_payload, teacher = frozen.load_snapshot(teacher_path, deadline)
        verify_recipes(student, teacher)
        self.student, self.cfg, self.dtype = frozen.restore_policy(self.payload, deadline)
        self.teacher, _, _ = frozen.restore_policy(teacher_payload, deadline)
        policy = self.payload["models"]["policy"]
        names = student_parameters(policy["trainable_names"], self.cfg.use_proprio,
                                   freeze_student_vision=freeze_student_vision)
        self.frozen_vision_names = vision_parameters(policy["state_dict"]) if freeze_student_vision else set()
        for name, parameter in self.student.named_parameters():
            parameter.requires_grad_(name in names)
        if freeze_student_vision and names != {n for n, p in self.student.named_parameters() if p.requires_grad}:
            raise ValueError("Trainable student parameters differ from the selected checkpoint parameters")
        if reuse_student_vision and any(p.requires_grad for p in self.student.vla.vision_backbone.parameters()):
            raise ValueError("Student vision backbone has trainable parameters")
        shared_identity = None
        if reuse_teacher_vision:
            from weaver_run.engine.task0_vision_identity import verify_shared_vision
            self.student.eval()
            self.teacher.eval()
            shared_identity = verify_shared_vision(self.payload, teacher_payload, student_model=self.student,
                                                   teacher_model=self.teacher)
        self.env, protocol = open_env(self.payload)
        self.provenance = dict(student_sha256=student["sha256"], teacher_sha256=teacher["sha256"],
                               trainable_actor_tensors=len(names), freeze_student_vision=freeze_student_vision,
                               frozen_vision_tensors=len(self.frozen_vision_names), training_rank=rank,
                               reuse_student_vision=reuse_student_vision, reuse_teacher_vision=reuse_teacher_vision,
                               shared_vision_identity=shared_identity, **protocol)
        self.obs = None
        self.states = list(range(rank, 50, world_size))
        self.rng = random.Random(seed + rank)
        self.state_index = 0
        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed(seed + rank)

    def next_chunk(self):
        import numpy as np
        import torch
        from initial_state_env import reset_with_initial_state
        from rl.utils import prepare_one_obs

        frozen.check_deadline(self.deadline, 5)
        if self.obs is None:
            if self.state_index == 0:
                self.rng.shuffle(self.states)
            state_id = self.states[self.state_index]
            self.state_index = (self.state_index + 1) % len(self.states)
            self.obs, _ = reset_with_initial_state(self.env, state_id, self.rng.randrange(2**31))
        inp = prepare_one_obs(self.cfg, self.student.processor, self.obs, self.env.task_description, self.dtype)
        batch = self.student.prepare_inputs_batch([inp])
        with torch.no_grad():
            features = None
            if self.reuse_student_vision:
                logits, _, features = self.student(batch, capture_vision_features=True)
            else:
                logits, _ = self.student(batch)
            _, _, actions = self.student.post_process(logits, deterministic=[False])
            actions = self.student.vla._unnormalize_actions(actions[0], self.cfg.unnorm_key).astype(np.float32)
        self.obs, n, finished = apply_chunk(self.env, actions)
        if finished is not None:
            self.obs = None
        return batch, n, finished, features

    def save_student(self, path, updates):
        """Publish only the new student; preserve the native evaluator's tensor contract."""
        import torch

        path = Path(path)
        state = self.payload["models"]["policy"]
        actual = self.student.state_dict()
        tensors = {k: actual[k].detach().to(device="cpu", dtype=v.dtype).clone()
                   for k, v in state["state_dict"].items()}
        manifest = copy.deepcopy(self.payload["manifest"])
        manifest.update(reason="task0_on_policy_distillation", saved_at_unix=time.time())
        manifest["steps"]["policy"] += updates
        manifest["metadata"]["run_id"] = Path(os.environ["ACCERL_EXPERIMENT_ROOT"]).name
        manifest["metadata"]["distillation"] = {k: self.provenance[k] for k in ("student_sha256", "teacher_sha256")}
        manifest["metadata"]["distillation"]["updates"] = updates
        if self.frozen_vision_names:
            manifest["metadata"]["distillation"]["freeze_student_vision"] = True
        if self.reuse_student_vision:
            manifest["metadata"]["distillation"]["reuse_student_vision"] = True
        if self.reuse_teacher_vision:
            manifest["metadata"]["distillation"]["reuse_teacher_vision"] = True
        new = dict(self.payload, manifest=manifest, models={"policy": dict(state, state_dict=tensors)})
        temp = path.with_suffix(".incomplete")
        with temp.open("wb") as stream:
            torch.save(new, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)

    def close(self):
        self.env.close()
