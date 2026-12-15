"""Read-only post-run audit of optional ten-task early refill telemetry.

Usage: python -B -m weaver_run.reference_site.refill_audit EXPERIMENT_PATH
Uses the experiment's existing run ID. Never reads or changes queue state.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(mode, snapshots, replay):
    """Check each grant against the preceding decision. Retain incomplete observations explicitly."""
    verify(mode in ("shadow", "limited"), "No refill telemetry expected")
    candidates, granted, completions, counts = {}, {}, {}, Counter()
    sequence = 0
    prior = None
    last = None
    for step, current in snapshots:
        verify(current["mode"] == mode, "Changed refill mode")
        verify(not current["dropped_events"], "Lost bounded log entries")
        last = current
        for row in current["events"]:
            sequence += 1
            verify(row["seq"] == sequence, "Noncontiguous event sequence")
            key, version = row["reason"], row["policy_version"]
            counts[key] += 1
            if key == "candidate":
                verify(row["closed"] and version >= 8 and row["gate_policy_version"] == version
                       and 0 <= row["eligible_next"] <= 1152
                       and row["active_real"] + row["pending_episode_count"] <= 2,
                       "Invalid candidate")
                candidates.setdefault(version, dict(observed_step=step, **row))
            elif key == "granted":
                aid = row["allocation_id"]
                verify(mode == "limited" and aid not in granted and aid is not None and row["closed"],
                       "Unexpected grant or repeated allocation")
                verify(prior and prior["reason"] == "candidate"
                       and prior["policy_version"] == version == row["granted_version"]
                       and prior["revision"] == row["revision"]
                       and prior["active_real"] + 1 == row["active_real"], "Unpaired grant")
                granted[aid] = row
            elif key in ("completed", "cancelled"):
                aid = row["allocation_id"]
                verify(aid in granted and aid not in completions
                       and granted[aid]["granted_ns"] == row["granted_ns"], "Unknown settlement")
                completions[aid] = row
            else:
                verify(key in ("stale_snapshot", "high_stock", "version_cap", "inflight",
                               "recovery", "env_budget", "action_budget"), "Unknown event")
            prior = row
        verify(current["grants"] == len(granted) and current["candidate_versions"] == len(candidates)
               and current["outstanding"] == len(granted) - len(completions), "Inconsistent counters")
    verify(last is not None, "No logged snapshots")
    per_version = Counter(x["granted_version"] for x in granted.values())
    verify(max(per_version.values(), default=0) <= 2, "Per-version cap exceeded")
    details = []
    for aid, grant in granted.items():
        settled = completions.get(aid)
        record = dict(allocation_id=aid, granted_version=grant["granted_version"],
                      outcome=settled["reason"] if settled else "pending_at_last_snapshot")
        if settled and settled["reason"] == "completed":
            sample = replay.get(settled["episode_id"])
            record.update(episode_id=settled["episode_id"], action_steps=settled["action_steps"],
                          finish_s=(settled["ts_ns"]-grant["granted_ns"])*1e-9)
            if sample:
                start, first, total, used = sample
                verify(total == record["action_steps"] and start >= grant["granted_ns"], "Replay mismatch")
                record.update(added_s=(start-grant["granted_ns"])*1e-9, used_actions=used,
                              first_use_s=None if first is None else (first-grant["granted_ns"])*1e-9)
            else:
                record["replay_missing"] = True
        details.append(record)
    return dict(mode=mode, events=sequence, counts=dict(counts), candidate_versions=len(candidates),
                candidates_before_zero=sum(x["active_real"]>0 for x in candidates.values()),
                first_candidate_by_version=candidates, grants=len(details), details=details,
                outstanding_at_last_snapshot=last["outstanding"], max_per_version=max(per_version.values(), default=0))


def audit(root):
    root = root.resolve(strict=True)
    experiment = json.loads((root / "experiment.json").read_bytes())
    receipt = json.loads((root / "training_queue_receipt.json").read_bytes())
    rid = receipt["run_id"]
    mode = experiment.get("early_refill", "off")
    database = root / "formal_v3/training/collection.sqlite"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        snapshots = []
        for (text,) in db.execute("SELECT details_json FROM events WHERE run_id=? AND workload IS NULL "
                                  "AND kind='data_pipeline_status' ORDER BY ts_ns,id", (rid,)):
            data = json.loads(text)
            snapshots.append((data["policy_step"], data["budget"]["early_refill"]))
        replay = {}
        if mode == "limited":
            replay = {eid: (start, first, actions, used) for eid, start, first, actions, used in db.execute(
                "WITH a AS (SELECT episode_id,added_ns,first_used_ns,policy_uses,"
                "json_extract(versions_json,'$.executed_actions') AS n FROM replay_samples "
                "WHERE run_id=? AND replay='policy') SELECT episode_id,min(added_ns),min(first_used_ns),"
                "sum(n),sum(CASE WHEN policy_uses>0 THEN n ELSE 0 END) FROM a GROUP BY episode_id", (rid,))}
    return dict(run_id=rid, git_commit=experiment["git_commit"], **summarize(mode,snapshots,replay))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
