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


def summarize(mode, snapshots, replay, *, final=False, gates=None):
    """Check each grant against the preceding decision. Retain incomplete observations explicitly."""
    verify(mode in ("shadow", "limited", "first-two"), "No refill telemetry expected")
    candidates, granted, completions, counts = {}, {}, {}, Counter()
    segments, sources, reserved_versions = {}, Counter(), set()
    segment_ids_known = True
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
            if "active_refill" in row:
                delta = int(key == "granted") - int(key in ("completed", "cancelled"))
                verify(0 <= row["active_refill"] <= row["active_real"]
                       and row["active_refill"] == len(granted)-len(completions)+delta,
                       "Invalid outstanding refill count")
            if key == "candidate":
                verify(row["closed"] and version >= 8 and row["gate_policy_version"] == version
                       and 0 <= row["eligible_next"] <= 1152
                       and row["active_real"] + row["pending_episode_count"] <= 2,
                       "Invalid candidate")
                candidate = dict(observed_step=step, **row)
                if gates is not None:
                    gate = gates.get(row["revision"])
                    verify(gate and gate["closed"] and gate["policy_version"] == version
                           and gate["eligible_next"] == row["eligible_next"], "Gate receipt mismatch")
                    candidate["source"] = gate["reason"]
                    sources[gate["reason"]] += 1
                    if gate["reason"] == "reserved":
                        reserved_versions.add(version)
                candidates.setdefault(version, candidate)
                if "gate_transitions" in row and "active_refill" in row:
                    verify(row["gate_transitions"] % 2 == 1, "Expected a closed gate")
                    segments.setdefault(row["gate_transitions"], candidate)
                    if mode == "first-two":
                        first = segments[row["gate_transitions"]]["policy_version"]
                        verify(first <= version <= first+1, "Candidate outside two-version window")
                else:
                    verify(mode != "first-two", "Missing closure identity")
                    segment_ids_known = False
            elif key == "window_expired":
                first = segments.get(row["gate_transitions"], {}).get("policy_version")
                verify(mode == "first-two" and row["closed"] and first is not None
                       and first == row["first_eligible_version"] and version > first+1,
                       "Unexpected expired window")
            elif key == "granted":
                aid = row["allocation_id"]
                verify(mode in ("limited", "first-two") and aid not in granted and aid is not None and row["closed"],
                       "Unexpected grant or repeated allocation")
                verify(prior and prior["reason"] == "candidate"
                       and prior["policy_version"] == version == row["granted_version"]
                       and prior["revision"] == row["revision"]
                       and prior.get("gate_transitions") == row.get("gate_transitions")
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
    verify(not final or not last["outstanding"], "Unsettled grants at shutdown")
    per_version = Counter(x["granted_version"] for x in granted.values())
    verify(max(per_version.values(), default=0) <= 2, "Per-version cap exceeded")
    per_closure = Counter(x.get("gate_transitions") for x in granted.values())
    if mode == "first-two":
        verify(max(per_closure.values(), default=0) <= 4, "Per-closure cap exceeded")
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
                verify(total == record["action_steps"] and grant["granted_ns"] <= start <= settled["ts_ns"]
                       and 0 <= used <= total and (first is None) == (used == 0)
                       and (first is None or first >= start), "Replay mismatch")
                record.update(added_s=(start-grant["granted_ns"])*1e-9, used_actions=used,
                              first_use_s=None if first is None else (first-grant["granted_ns"])*1e-9)
            else:
                record["replay_missing"] = True
        details.append(record)
    return dict(mode=mode, events=sequence, counts=dict(counts), candidate_versions=len(candidates),
                max_per_closure=max(per_closure.values(), default=0) if segment_ids_known else None,
                final_snapshot=final, versions_first_candidate_active=sum(
                    x["active_real"] > 0 for x in candidates.values()),
                first_candidate_by_closure=segments if segment_ids_known else None,
                closures_first_candidate_original_active=sum(
                    x["active_real"] > x["active_refill"] for x in segments.values()) if segment_ids_known else None,
                candidate_events_by_source=dict(sources) if gates is not None else None,
                reserved_candidate_versions=len(reserved_versions) if gates is not None else None,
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
        gates = {}
        final = False
        for kind,text in db.execute("SELECT kind,details_json FROM events WHERE run_id=? AND workload IS NULL "
                "AND kind IN ('data_pipeline_status','early_refill_final','rollout_inventory_gate_decision') "
                "ORDER BY ts_ns,id", (rid,)):
            data = json.loads(text)
            if kind == "rollout_inventory_gate_decision":
                verify(data["revision"] not in gates, "Duplicate gate revision")
                gates[data["revision"]] = data
                continue
            verify(not final, "Another refill snapshot after shutdown")
            final = kind == "early_refill_final"
            snapshots.append((data["policy_step"], data["budget"]["early_refill"]))
        replay = {}
        if mode in ("limited", "first-two"):
            replay = {eid: (start, first, actions, used) for eid, start, first, actions, used in db.execute(
                "WITH a AS (SELECT episode_id,added_ns,first_used_ns,policy_uses,"
                "json_extract(versions_json,'$.executed_actions') AS n FROM replay_samples "
                "WHERE run_id=? AND replay='policy') SELECT episode_id,min(added_ns),min(first_used_ns),"
                "sum(n),sum(CASE WHEN policy_uses>0 THEN n ELSE 0 END) FROM a GROUP BY episode_id", (rid,))}
    return dict(run_id=rid, git_commit=experiment["git_commit"],
                **summarize(mode, snapshots, replay, final=final, gates=gates if final or gates else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
