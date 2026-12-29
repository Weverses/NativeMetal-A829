# SPDX-License-Identifier: MIT
"""Compare driver metrics only after checking the board's measurement conditions."""
import json
import math
import sys

from checks import require


def load(folder):
    report = json.loads((folder / "report.json").read_text())
    require(report["target"] == "OPD2515" and report["result"] == "PASS", f"ineligible run: {folder}")
    phases = report["phases"]
    require(len({p["name"] for p in phases}) == len(phases) == 67 and all(p["result"] == "PASS" for p in phases),
            "incomplete tablet checks")
    require(report["meta"]["profile"] == "opd2515-gpu-v1", "unknown workload profile")
    pre = report["meta"]["preconditions"]
    require(not pre["bg_noise_detected"] and pre["gpu_busy_pct"] <= 10, "background activity at start")
    require(report["metrics"] and all(math.isfinite(v) and v > 0 for v in report["metrics"].values()),
            "missing or invalid measurement")
    return report


def compare(board, baseline, candidate, limit):
    require(baseline.resolve() != candidate.resolve(), "use two independent measurements")
    require(limit is None or (math.isfinite(limit) and limit >= 0), "expected a non-negative threshold")
    a, b = load(baseline), load(candidate)
    require(a["meta"]["build_info"] == b["meta"]["build_info"], "changed OS, kernel or boot flags")
    require([p["name"] for p in a["phases"]] == [p["name"] for p in b["phases"]]
            and a["metrics"].keys() == b["metrics"].keys(), "changed workload or metrics")
    require(a["refused"] == b["refused"], "compiler coverage changed: compare identical workloads")
    pa, pb = (r["meta"]["preconditions"] for r in (a, b))
    require(pa.keys() == pb.keys() and abs(pa["start_tsens_max_c"] - pb["start_tsens_max_c"]) < 4
            and pa["bl_pct"] == pb["bl_pct"], "incompatible starting conditions")
    sys.path.insert(0, str(board.resolve() / "scripts"))
    from daily_workload_lib import diff_runs
    decision = diff_runs(a, b)
    for warning in decision["warnings"]:
        print(warning["message"], file=sys.stderr)
    require(decision["comparable"], "board preconditions differ")
    print(f'{a["source"]} → {b["source"]}\n')
    print("| Metric (lower is better) | Baseline | Candidate | Change |\n|---|---:|---:|---:|")
    failed = []
    for key, old in a["metrics"].items():
        new = b["metrics"][key]
        delta = 100 * (new - old) / old
        print(f"| {key} | {old:.4f} | {new:.4f} | {delta:+.2f}% |")
        if limit is not None and delta > limit and any(m in key for m in (".median_", ".p50_", ".peak_")):
            failed.append(key)
    require(not failed, "regression threshold exceeded: " + ", ".join(failed))
