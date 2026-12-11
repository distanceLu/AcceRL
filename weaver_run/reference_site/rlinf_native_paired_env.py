"""Drive the pinned RLinf evaluator with a paired single-case reset in an existing EGL worker."""


class SingleLiberoSlot:
    """The same LIBERO simulator calls as RLinf's vector transport, in one EGL process."""

    def __init__(self, simulator):
        self.sim = simulator

    def seed(self, seed):
        self.sim.seed(seed)

    def reset(self, id):
        self.sim.reset()

    def set_init_state(self, init_state, id):
        self.sim.set_init_state(init_state[0])

    def step(self, actions, ids=None):
        import numpy as np
        obs, reward, done, info = self.sim.step(actions[0])
        return [obs], np.array([reward]), np.array([done], dtype=bool), [info]

    def reconfigure_env_fns(self, env_fn_params, reconfig_env_idx):
        raise ValueError("A paired slot must keep its assigned Spatial task for the episode")


def native_paired_env(task_id):
    import numpy as np
    from hydra import compose, initialize_config_dir
    from pathlib import Path
    import os
    from rlinf.envs.action_utils import prepare_actions_for_libero
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    config_dir = Path(os.environ["EMBODIED_PATH"]) / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = compose(config_name="libero_spatial_grpo_openvlaoft").env.eval
    warmup = int(cfg.get("num_steps_wait", 15))
    if cfg.reset_gripper_open or cfg.max_episode_steps != 512 or warmup != 15 or not cfg.is_eval:
        raise ValueError("Unexpected upstream Spatial GRPO eval protocol")

    class NativeSlotEnv(LiberoEnv):
        def _init_env(self):
            self.env = SingleLiberoSlot(self.get_env_fns()[0]())

    cfg.specific_reset_id = task_id * 50
    runner = NativeSlotEnv(cfg=cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)
    if runner.task_ids[0] != task_id:
        raise ValueError("Unexpected startup task for native Spatial evaluator")
    # Run upstream reset/step/obs and gripper mapping; select each paired initial state explicitly.
    class PairedCase:
        def __init__(self):
            self.initial_states = runner.task_suite.get_task_init_states(task_id)
            self.task_description = runner.task_descriptions[0]
            self.num_steps_wait = warmup
            self.max_episode_steps = int(cfg.max_episode_steps)
            self.env = runner.env
            self.episode_idx = 0

        @staticmethod
        def observation(obs):
            return {k: obs[k][0].cpu().numpy() for k in ("main_images", "wrist_images", "states")}

        def reset(self, seed):
            runner.seed = seed
            runner.is_start = False
            step_id = task_id * 50 + self.episode_idx
            obs, _ = runner.reset(reset_state_ids=np.array([step_id], dtype=np.int64))
            if (runner.task_ids[0], runner.trial_ids[0]) != (task_id, self.episode_idx):
                raise ValueError("Native eval selected a different task or initial state")
            return self.observation(obs), {}

        def step(self, action):
            action = prepare_actions_for_libero(np.asarray(action)[None].copy(), "openvla_oft")
            obs, reward, _, truncated, info = runner.step(action, auto_reset=False)
            success = bool(info["episode"]["success_once"][0])
            return self.observation(obs), float(reward[0]), success, bool(truncated[0]), {"is_success": success}

        def close(self):
            runner.env.sim.close()

    return PairedCase()
