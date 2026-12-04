"""Install observers for the three native RLinf arms when their modules load."""
import os

if os.environ.get("ACCERL_ROLLOUT_COUNTER_DIR"):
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

    class CounterImports:
        def find_spec(self, fullname, path, target=None):
            if fullname not in targets:
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec is None:
                return None
            load = spec.loader.exec_module
            def install(module):
                load(module)
                import counts
                name, observers = targets[fullname]
                for observer in observers:
                    getattr(counts, observer)(getattr(module, name))
            spec.loader.exec_module = install
            return spec

    sys.meta_path.insert(0, CounterImports())
