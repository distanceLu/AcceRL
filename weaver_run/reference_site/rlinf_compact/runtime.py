"""Actor import bridge, active only inside the experimental mount namespace."""
import json
from functools import wraps
from pathlib import Path
import time


def activate(cls, variant, strategy, *, balance_rows=False, probe_balance=False, probe_repeat=False,
             strict_update=False):
    from .compact import install
    if variant == 'align' or probe_balance:
        from .align import probe  # Check dependencies in the CPU namespace, before collecting trajectories.
        assert callable(probe)
    if strict_update and not probe_repeat:
        raise RuntimeError('strict replay must be explicitly requested')
    if probe_repeat:
        from .repeat import probe
        if variant!='compact' or balance_rows or probe_balance or not callable(probe):
            raise RuntimeError('unsupported repeat diagnostic')
    if getattr(cls, '_weaver_compact', None) is not None:
        raise RuntimeError('duplicate actor patch')

    # Ray may sanitize parent environment variables. Use the logger path
    # already checked in Hydra admission, then validate the live FSDP mode.
    directory = None
    order = cls._order_training_batch

    @wraps(order)
    def identify(self):
        nonlocal directory
        directory = Path(self.cfg.runner.logger.log_path).parent/'compact'
        if self.model.sharding_strategy.name.lower() != strategy:
            raise RuntimeError('FSDP used a different sharding strategy')
        return order(self)

    cls._order_training_batch = identify

    def emit(event):
        import torch.distributed as dist
        rank = dist.get_rank()
        if dist.get_world_size() != 4 or event.get('rank',rank) != rank:
            raise RuntimeError('expected the admitted four-rank actor')
        if directory is None or directory.resolve(strict=True) != directory:
            raise RuntimeError('invalid worker output')
        payload = dict(event, rank=rank, experiment_variant=variant,
                       sharding=strategy, timestamp_ns=time.time_ns())
        with (directory/f'rank{rank}.jsonl').open('a',encoding='utf-8') as log:
            log.write(json.dumps(payload,allow_nan=False)+'\n')

    install(cls, variant, emit, balance_rows=balance_rows,probe_balance=probe_balance)
    cls._weaver_probe_balance = probe_balance
    cls._weaver_probe_repeat = probe_repeat
    cls._weaver_strict_update = strict_update
    cls._weaver_compact = (variant, strategy)
    cls._weaver_balance_rows = balance_rows
