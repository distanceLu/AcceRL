"""Install observers for the three native RLinf arms when their modules load."""
import os

if os.environ.get("ACCERL_ROLLOUT_COUNTER_DIR"):
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    import sys
    from importlib.machinery import PathFinder

    targets = {
        "rlinf.envs.sim.libero.libero_env": ("LiberoEnv", ("observe_environment",)),
        "rlinf.workers.env.env_worker": ("EnvWorker", ("observe_export",)),
        "rlinf.workers.actor.embodied_fsdp_actor_worker": (
            "EmbodiedFSDPActor", ("observe_batch", "observe_training")),
        "rlinf.workers.actor.async_ppo_fsdp_worker": (
            "AsyncPPOEmbodiedFSDPActor", ("observe_training",)),
    }
    policy_module = "rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model"

    matched_mode = os.environ.get("ACCERL_MATCH_MODE")
    driver_module = None
    if matched_mode:
        driver_module = ("rlinf.runners.async_ppo_embodied_runner" if matched_mode.startswith("async")
                         else "rlinf.runners.embodied_runner")
    system_arm = os.environ.get("ACCERL_SYSTEM_ARM")
    rollout_module = "rlinf.workers.rollout.hf.huggingface_worker" if "ACCERL_TRAINING_SEED" in os.environ or system_arm else None
    async_rollout_module = (
        "rlinf.workers.rollout.hf.async_huggingface_worker"
        if system_arm in ("scheduled", "bidir", "partial_bidir")
        else None
    )

    class CounterImports:
        def find_spec(self, fullname, path, target=None):
            if fullname not in targets and fullname not in (policy_module, "tensorflow", driver_module, rollout_module, async_rollout_module):
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec is None:
                return None
            load = spec.loader.exec_module
            def install(module):
                load(module)
                if fullname == "tensorflow":
                    # Prevent another import in the worker from claiming PyTorch's GPU first.
                    module.config.set_visible_devices([], "GPU")
                    return
                if fullname == driver_module:
                    from matched import install_runner
                    install_runner(module, matched_mode, int(os.environ["ACCERL_MATCH_ACTION_TARGET"]),
                                   os.environ["ACCERL_ROLLOUT_COUNTER_DIR"])
                    return
                if fullname == rollout_module:
                    if "ACCERL_TRAINING_SEED" in os.environ:
                        from matched import seed_rollout_worker
                        seed_rollout_worker(module.MultiStepRolloutWorker)
                    if system_arm:
                        from system_gate import install_role_mps_init, record_role_method
                        if system_arm in ("bidir", "partial_mps", "partial_bidir"):
                            install_role_mps_init(module.MultiStepRolloutWorker, "rollout")
                        record_role_method(module.MultiStepRolloutWorker, "predict", "rollout")
                    return
                if fullname == async_rollout_module:
                    from system_gate import install_rollout_gate
                    install_rollout_gate(module.AsyncMultiStepRolloutWorker)
                    return
                if fullname == policy_module:
                    from policy_images import adapt_policy
                    adapt_policy(module.OpenVLAOFTForRLActionPrediction)
                    return
                import counts
                name, observers = targets[fullname]
                for observer in observers:
                    getattr(counts, observer)(getattr(module, name))
                if system_arm and "observe_training" in observers:
                    from system_gate import install_actor_gate, install_role_mps_init, record_role_method
                    if system_arm in ("bidir", "partial_mps", "partial_bidir") and name == "EmbodiedFSDPActor":
                        install_role_mps_init(getattr(module, name), "actor")
                    record_role_method(getattr(module, name), "run_training", "actor")
                    if system_arm in ("scheduled", "bidir", "partial_bidir") and name == "AsyncPPOEmbodiedFSDPActor":
                        install_actor_gate(
                            getattr(module, name),
                            enable_bidir_yield=(system_arm in ("bidir", "partial_bidir")),
                        )
            spec.loader.exec_module = install
            return spec

    sys.meta_path.insert(0, CounterImports())
