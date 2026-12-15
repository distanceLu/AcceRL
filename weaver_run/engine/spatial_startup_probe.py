"""Bounded, four-rank replay of the Spatial throughput recipe through its first publications."""
from contextlib import closing
import json
import math

if __package__:
    from .spatial_short_run import HARD_LIMIT_SECONDS, STEADY_SECONDS, steady_seconds, connect, publication_rows, weights
else:
    from spatial_short_run import HARD_LIMIT_SECONDS, STEADY_SECONDS, steady_seconds, connect, publication_rows, weights

STARTUP_LIMIT = 660
STARTUP_SAVE_RESERVE = 120
REFERENCE = "261204_sp10_mf_opt_throughput_s1"
RECIPE = dict(model_free=True, model_free_opt="throughput", batch_autotune=True, trajectory_jit=True,
              all_spatial_tasks=True, pretrained_policy="traj1", real_env_step_budget=11_000_000,
              spatial_comparison=True, spatial_short_run=True, real_workers=12, trainer_compile="on",
              trainer_mps_percent=95, real_sampling="uniform_blocks", num_eval_workers=0,
              compile_action_inference=True, fp8_base_linear=True, fp8_bf16_forward=True,
              no_micro_cache_trim=True, rollout_inventory_gate=True, real_episodes_per_minute=0)


def comparison_limit(short_run, startup, early_refill='off'):
    if startup:
        if not short_run or early_refill != 'off':
            raise ValueError("Startup probe requires the Spatial short-run pipeline")
        return STARTUP_LIMIT
    # Preserve the same warmup and checkpoint allowance for both window lengths.
    return HARD_LIMIT_SECONDS + (steady_seconds(early_refill) - STEADY_SECONDS) if short_run else 86400


def validate_recipe(record):
    if (record.get("benchmark","libero_spatial") != "libero_spatial" or
            record.get("policy_train_start_step", 0) != 0 or record.get("max_policy_updates") is not None or
            record.get("jit_train_micro") is not None or record.get("distributed_deferred_forward_vote", False) or
            record.get("policy_backend", "zero2") != "zero2" or record.get("flat_ipc_weights", False) or
            record.get("trainer_yield_gate", False) or
            any(record.get(k) is not None for k in ("policy_lr", "value_lr", "kl_coef", "policy_warmup_steps", "value_warmup_steps", "policy_lr_decay_steps", "policy_lr_min_ratio")) or
            any(record.get(k) != v for k,v in RECIPE.items())):
        raise ValueError("Startup probe requires the fixed four-card Spatial throughput recipe from pos=162")


def stop_due(directory, run_id):
    if not run_id or not (directory/"collection.sqlite").is_file():
        return False
    with closing(connect(directory)) as db:
        return 2 in publication_rows(db, run_id)


def compile_evidence(directory, run_id):
    registrations, first = {}, {}
    with closing(connect(directory)) as db:
        acks = publication_rows(db,run_id)
        for actor, kind, raw in db.execute("SELECT actor_id,kind,details_json FROM events WHERE run_id=? "
                "AND actor='policy_trainer' AND kind IN ('policy_trainer_compiled','policy_trainer_compile_first_update')",
                (run_id,)):
            details = json.loads(raw)
            rank = int(actor)
            target = registrations if kind == "policy_trainer_compiled" else first
            if rank in target or details.get("rank") != rank:
                raise ValueError("Duplicate or misidentified rank compile evidence")
            target[rank] = details
    if set(registrations) != set(range(4)) or set(first) != set(range(4)):
        raise ValueError("Expected four independent trainer registration and first-update records")
    if any(i not in acks for i in (0,1,2)) or not acks[0] < acks[1] < acks[2]:
        raise ValueError("Expected ordered P0/P1/P2 publication ACKs")
    rows = {}
    for rank, reg in registrations.items():
        observed = first[rank]
        counters = observed["counters_delta"]
        if (not reg["compiled"] or not reg["shared"] or not observed["registered"] or observed["optimizer_step"] != 1
                or any(type(counters.get(k)) != int or counters[k] < 0 for k in
                       ("fxgraph_cache_hit","fxgraph_cache_miss","fxgraph_cache_bypass"))
                or not math.isfinite(observed["train_wall_s"]) or observed["train_wall_s"] <= 0):
            raise ValueError("Shared Inductor registration or first-update counters missing")
        rows[str(rank)] = dict(train_wall_s=observed["train_wall_s"],counters=counters,
                               inductor_dir=reg["inductor_cache_dir"],triton_dir=reg["triton_cache_dir"])
    return dict(run_id=run_id, ranks=rows, ack_ns={str(i):acks[i] for i in (0,1,2)},
                p0_to_p1_s=(acks[1]-acks[0])/1e9,p1_to_p2_s=(acks[2]-acks[1])/1e9)


def build_startup_report(root, receipt, record):
    data = root/"formal_v3/training"
    report = compile_evidence(data,receipt["run_id"])
    other = root.parent/REFERENCE
    baseline = json.loads((other/"experiment.json").read_bytes())
    validate_recipe(baseline)
    reference_run = json.loads((other/"queue_receipt.json").read_bytes())["run_id"]
    reference = compile_evidence(other/"formal_v3/training",reference_run)
    for rank,row in report["ranks"].items():
        if any(row[k] != reference["ranks"][rank][k] for k in ("inductor_dir","triton_dir")):
            raise ValueError("Probe and reference did not use the same rank cache directories")
    report.update(protocol="spatial_startup_p2_v1", git_commit=record["git_commit"],
        reference=dict(reference, experiment=REFERENCE, git_commit=baseline["git_commit"]),
        initial=weights(data/"checkpoints_initial",receipt["run_id"],"initial"),
        final=weights(data/"checkpoints",receipt["run_id"],"final"),stop_trigger=receipt["stop_trigger"])
    if report["final"]["policy_step"] < 2:
        raise ValueError("Final checkpoint precedes the P2 publication")
    return report
