"""Read-only 1 vs 2 worker comparison, using a finished unified evaluation arm on each side.

python -B -m weaver_run.reference_site.compare_spatial_workers SINGLE_ARM_DIR DUAL_ARM_DIR
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from weaver_run.reference_site import unified_spatial_eval as ev
from weaver_run.reference_site import spatial_eval_lanes as lanes
from frozen_policy_eval import digest


def read(path):
    return json.loads(path.read_bytes())


def standard_identity(doc):
    data = dict(doc["identity"])
    data.pop("eval_workers_per_gpu", None)
    data["engine"] = dict(data["engine"], package=str(Path(data["engine"]["package"]).resolve(strict=True)))
    return data


def compare_card(i, gpu, cases, hashes, single, dual):
    check = lanes.check
    check(single["gpu"] == dual["gpu"] == gpu and single["complete"] and dual["complete"]
          and single["identity"].get("eval_workers_per_gpu", 1) == 1
          and dual["identity"]["eval_workers_per_gpu"] == 2, "Wrong width or device")
    ident = standard_identity(single)
    check(ident == standard_identity(dual) and single["load_audit"] == dual["load_audit"]
          and ident["cases_sha256"] == digest(cases) and ident["paired_state_hashes_sha256"] == digest(hashes),
          "Different model, backend, reference cases or software")
    render = single["renderer"]
    check(render["backend"] == "egl" and render["requested"]["uuid"] == gpu
          and render["cuda_visible_devices"] == gpu and render["requested"]["pci"] == render["actual"]["pci"]
          and render["requested"] == dual["workers"][0]["renderer"]["requested"]
          and render["requested"] == dual["workers"][1]["renderer"]["requested"], "Rendering devices differ")
    check(len(single["trace_sessions"]) == 1 and all(w["trace_session"] == single["trace_sessions"][0]
          for w in dual["workers"]), "Different loaded model or trace session")
    mismatches = Counter()
    examples = []
    check(len(single["rows"]) == len(dual["rows"]) == len(cases), "Missing episodes")
    for a,b,case in zip(single["rows"],dual["rows"],cases):
        key = case["pair_id"]
        check(a["initial_state_hash"] == b["initial_state_hash"] == hashes[key]
              and all(a[k] == b[k] == v for k,v in case.items()), "Cases are misaligned")
        check(a["first_action"]["model_sha256"] == b["first_action"]["model_sha256"] == dual["model_sha256"],
              "Mismatched model fingerprint")
        fields = ["first." + k for k in ("qpos", "qvel", "raw_rgb", "full_image", "state", "pixel_values",
            "input_ids", "attention_mask", "logits", "tokens", "actions") if a["first_action"][k] != b["first_action"][k]]
        fields.extend(k for k in ("action_chunks", "action_tokens_sha256", "steps", "success",
                      "termination", "episode_return", "reset_env_steps") if a[k] != b[k])
        if fields:
            mismatches.update(fields)
            examples.append(dict(pair_id=key, different=fields))
    return dict(shard=i, cases=len(cases), mismatches=dict(mismatches), affected=len(examples), examples=examples)


def arm_seconds(path, width):
    report = read(path.parent / "unified_eval_summary.json")
    check = lanes.check
    check(report["complete"] and report.get("eval_workers_per_gpu", 1) == width
          and report["eval_profile"] == "no_cudnn_sdp" and report["first_action_trace_version"] == 1,
          "Wrong profile, incomplete report, or no trace")
    seconds = report["results"][path.name]["eval_seconds"]
    check(0 < seconds < float("inf"), "Invalid wall clock")
    return seconds


def compare(single, dual):
    one = arm_seconds(single, 1)
    two = arm_seconds(dual, 2)
    parents = lanes.original_shards(ev.site._stage1c_reference(all_cases=True), ev.TASKS)
    results = []
    pids = set()
    work = []
    for i,(cases, hashes) in enumerate(parents):
        file = f"public_p0_weaver_shard{i}.json"
        raw = [read(dual / lanes.worker_name(i,j) / file) for j in (0, 1)]
        ids = [d["renderer"]["pid"] for d in raw]
        pids.update(ids)
        gpu = ev.site.GPU_UUIDS[i]
        merged = lanes.combine(i, gpu, cases, hashes, raw, ids)
        lanes.check(merged == read(dual / file), "Saved card does not match its two raw workers")
        results.append(compare_card(i, gpu, cases, hashes, read(single/file), merged))
        for lane,doc in enumerate(raw):
            work.append(dict(shard=i, lane=lane, n=len(doc["rows"]),
                        actions=sum(r["steps"] for r in doc["rows"]),
                        action_blocks=sum(r["action_chunks"] for r in doc["rows"])))
    lanes.check(len(pids) == 8 and sum(d["cases"] for d in results) == 300, "Worker or coverage mismatch")
    passed = not any(d["affected"] for d in results)
    return dict(exact=passed, cards=results, work=work, one_seconds=one, two_seconds=two,
                episodes_per_minute=[18000/one,18000/two], verified_speedup=one/two if passed else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single", type=Path)
    parser.add_argument("dual", type=Path)
    args = parser.parse_args()
    report = compare(args.single.resolve(strict=True), args.dual.resolve(strict=True))
    print(json.dumps(report, indent=2))
    if not report["exact"]:
        raise SystemExit(2)

