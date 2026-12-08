"""Exact executed-action milestones for the Spatial-10 comparison."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import time


ACTION_BUDGET = 1_000_000
# A one-action success consumes one action plus ten settling steps.
PHYSICAL_LIMIT = ACTION_BUDGET * 11
ENGINE = Path("/mnt/data/lcx1/dong/rlinf-baseline-28dea4b/venv/lib/python3.11/site-packages/mujoco")


def action_milestones(action_budget):
    if type(action_budget) is not int or action_budget < 4:
        raise ValueError("Expected a policy action budget of at least four")
    return tuple((action_budget * quarter + 3) // 4 for quarter in range(1, 5))


MILESTONES = action_milestones(ACTION_BUDGET)


def engine_overlay(root):
    directory = root / "mujoco337-only"
    directory.mkdir(exist_ok=True)
    link = directory / "mujoco"
    if not link.is_symlink():
        link.symlink_to(ENGINE.resolve(strict=True), target_is_directory=True)
    if link.resolve(strict=True) != ENGINE.resolve(strict=True):
        raise ValueError(f"Unexpected physics engine in {directory}")
    return directory


def mapped_engine():
    import mujoco
    libraries = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                 if "/libmujoco.so." in line}
    expected = str((ENGINE / "libmujoco.so.3.3.7").resolve(strict=True))
    if (mujoco.mj_versionString() != "3.3.7" or mujoco.__version__ != "3.3.7"
            or Path(mujoco.__file__).resolve().parent != ENGINE.resolve() or libraries != {expected}):
        raise RuntimeError(f"Unexpected MuJoCo package or mapped engine: {mujoco.__file__}, {libraries}")
    return dict(version=mujoco.mj_versionString(), package=mujoco.__file__, mapped_libraries=sorted(libraries))


def preserve_milestone(snapshot, threshold, action_budget=ACTION_BUDGET):
    snapshot = Path(snapshot)
    manifest = json.loads((snapshot / "manifest.json").read_bytes())
    budget = manifest["metadata"]["budget_status"]
    if (threshold not in action_milestones(action_budget) or budget["policy_action_budget"] != action_budget
            or not threshold <= budget["known_action_steps"] <= action_budget):
        raise ValueError(f"Action requirement for checkpoint {threshold} was not met: {budget}")
    parent = snapshot.parent / "action_milestones"
    parent.mkdir(exist_ok=True)
    destination = parent / str(threshold)
    # Both source files are replaced atomically by the sole training driver.
    # Hard links retain their original inodes after the next publication.
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        for name in ("latest_weights.pt", "manifest.json"):
            os.link(snapshot / name, stage / name)
        measurement = dict(target_policy_actions=threshold, policy_step=manifest["steps"]["policy"],
                           known_action_steps=budget["known_action_steps"], known_reset_steps=budget["known_reset_steps"],
                           recorded_unix=time.time(), run_started_ns=os.environ.get("ACCERL_RUN_STARTED_NS"))
        (stage / "measurement.json").write_text(json.dumps(measurement, indent=2) + chr(10), encoding="utf-8")
        stage.rename(destination)
    return destination

def consumed_sample_counts(store, records, sample_ids):
    """Count applied actions in committed learner shards, before replay record release."""
    ages, uses = Counter(), Counter()
    version = store.versions[0]
    tokens = consumed = unique = 0
    for sid in sample_ids:
        sample = store.samples[sid]
        segment = store.segments[sample['segment_id']]
        # LIBERO-Spatial uses eight actions of seven components per model chunk.
        mask = segment.action_mask[sample['index']].reshape(8, 7)
        valid = int(mask.any(axis=-1).sum())
        tokens += int(mask.sum())
        consumed += valid
        if sample['uses'] == 1:
            unique += valid
        ages[version - records[sid]['generation_policy_version']] += 1
        uses[sample['uses']] += 1
    return dict(policy_version=version, policy_lag_histogram=dict(ages), successful_use_histogram=dict(uses),
                consumed_valid_actions=consumed, unique_valid_actions=unique, valid_action_tokens=tokens)
