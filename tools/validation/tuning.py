# SPDX-License-Identifier: MIT
"""Isolate each A829 optimization on one signed binary, then trace it separately."""
import re
import time
from statistics import median

from checks import check, require, save

# A process per switch: the backend reads these once at initialization.
TRIALS = {
    "depth": ("NATIVE_METAL_A829_LRZ_PREFIX", "./mrt --depth-prefix"),
    "feedback": ("NATIVE_METAL_A829_FBD_REUSE", "./fbd_reuse"),
    "shader": ("NM_AIR_FETCH_WINDOW", "./fetch_window"),
    "filters": ("NM_AIR_FETCH_WINDOW", "./filters borders.metal"),
}


def values(test, text):
    if test == "depth":
        rows = re.findall(r"depth-prefix (less|greater) .*?median=([\d.]+) ms .*?wrong=0 lrz=(\d+)/9", text)
        require([r[0] for r in rows] == ["less", "greater"], "missing LRZ results or incorrect pixels")
        return {f"{side}_ms": float(v) for side, v, _ in rows}, tuple(int(n) for _, _, n in rows)
    if test == "feedback":
        m = re.search(r"mrt=6 draws=513 frames=14 submit_wait_ms median=([\d.]+).*?wrong=0/11010048 mode=1 fetches=7168 drains=(\d+)", text)
        require(m, "incorrect feedback pixels, counters or mode")
        return {"submit_wait_ms": float(m[1])}, int(m[2])
    if test == "filters":
        check(test, text)
        rows = re.findall(r"^PASS (filter36|nested36) +groups=512 +([\d.]+) us GPU$", text, re.M)
        require(len(rows) == 2, "missing full filter dispatches")
        return {f"{name}_us": float(v) for name, v in rows}, None
    rows = re.findall(r"PASS (tex_lags|buf_lags|buf_control) pixels=131072 groups=16x8 tpg=16x16 median_us=([\d.]+) samples=9", text)
    require({r[0] for r in rows} == {"tex_lags", "buf_lags", "buf_control"}, "missing shader timing or readback")
    return {f"{name}_us": float(v) for name, v in rows}, None


def measure(out, report, directory, prefix, remote):
    report["meta"]["profile"] = "a829-controlled-v1"
    report["samples"] = {}
    knobs = sorted({k for k, _ in TRIALS.values()})
    for test, (switch, cmd) in TRIALS.items():
        samples = report["samples"][test] = []
        # Keep all other experiments on their reference path.
        controls = " ".join(f"{key}=0" for key in knobs if key != switch)
        base = prefix + controls + " NATIVE_METAL_FORCE_SYSMEM=1 NM_GPU_TIMESTAMPS=1 "
        for i, active in enumerate((0, 1, 1, 0, 1, 0, 0, 1, 1)):
            diagnose = i == 8
            label = f"{test}-{'trace' if diagnose else i}-{'B' if active else 'A'}"
            phase = dict(name=label, result="FAIL")
            log = out / (label + ".log")
            start = time.monotonic()
            try:
                opts = "NATIVE_METAL_LOG_W128=1 " if test in ("shader", "filters") else ""
                if diagnose:
                    opts += 'NATIVE_METAL_PROFILE_PASSES=diagnose TMPDIR="$PWD/" '
                text = remote(base + opts + f"{switch}={active} perl -e 'alarm 75; exec @ARGV' " + cmd, timeout=85, log=log)
                err = log.with_suffix(".err").read_text(errors="replace")
                require(f"test driver={directory}/NMAdrenoMetal.bundle" in err, "driver image mismatch")
                metrics, hits = values(test, text)
                require(all(x > 0 for x in metrics.values()), "invalid timing")
                if test in ("shader", "filters"):
                    hits = [s for s in err.splitlines() if "FETCH-WINDOW cap=10 fn=" in s]
                if diagnose:
                    trace = remote(prefix + 'cat nm-gpu-*.trace && rm nm-gpu-*.trace',
                                   log=out / (test + ".trace"))
                    require("D " in trace and "P " in trace, "profile missing diagnostics")
                else:
                    samples.append(dict(active=active, metrics=metrics, counters=hits))
                phase["result"] = "PASS"
                print(label, metrics, hits, flush=True)
            finally:
                phase["duration_s"] = time.monotonic() - start
                report["phases"].append(phase)
                save(out, report)
        a_hits, b_hits = [[r["counters"] for r in samples if r["active"] == mode] for mode in (0, 1)]
        if test == "depth":
            require(all(x == (0, 0) for x in a_hits) and all(x == (9, 9) for x in b_hits),
                    "LRZ prefix did not exercise both paths")
        elif test == "feedback":
            require(max(b_hits) < min(a_hits), "no redundant feedback drains eliminated")
        elif test == "shader":
            require(not any(a_hits) and all({s.split("fn=")[1].split()[0] for s in records} == {"buf_lags"}
                                            for records in b_hits), "wrong automatic scheduler selections")
        elif test == "filters":
            require(not any(a_hits + b_hits), "unexpected scheduling change to a high-residency filter")
        for metric in samples[0]["metrics"]:
            a, b = [median(r["metrics"][metric] for r in samples if r["active"] == mode) for mode in (0, 1)]
            report["metrics"].update({f"{test}.{metric}.A": a, f"{test}.{metric}.B": b,
                                      f"{test}.{metric}.change_pct": (b - a) * 100 / a})
