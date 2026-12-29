# SPDX-License-Identifier: MIT
"""Measure A829 attachment traffic without overriding the normal render mode."""
import re
import sys
from statistics import median

from build import TOOLS
from checks import require

sys.path.insert(0, str(TOOLS))
from pass_timeline import batches

# Each entry has an isolated process switch. The depth switch disables the optimization.
CASES = {
    "restore": ("NATIVE_METAL_A829_GMEM_COST", ["./attachment_traffic", "restore"]),
    "depth": ("NATIVE_METAL_DISABLE_A829_RO_DEPTH_STORE", ["./attachment_traffic", "depth"]),
    "sparse": ("NATIVE_METAL_A829_GMEM_COST", ["./sparse_tiles"]),
    "texture": ("NM_A829_SAMPLE_UBWC", ["./sample_ubwc"]),
}


def readback(case, active, text, err):
    if case == "sparse":
        m = re.fullmatch(r"sparse-tiles 2560x1440 draws=24 median=([\d.]+) ms .* wrong=0 vsc=9/9", text)
        require(m, "sparse repaint changed pixels or missed VSC")
        return {"repaint_ms": float(m[1])}
    if case == "texture":
        rows = re.findall(r"^PASS (\w+) median_us=([\d.]+) upload_us=([\d.]+) patch_us=([\d.]+) read_us=([\d.]+)$",
                          text, re.M)
        require([r[0] for r in rows] == ["ramp_512x256", "noise_1024x1024", "ramp_1024x1024", "noopt_1024x1024"],
                "missing texture readbacks")
        layouts = re.findall(r"\[NM-TEX-LAY\] .*?lay=(\w+) .*?fmt=70 stg=0 usg=0x1 ", err)
        require(layouts == (["UBWC"] * 3 + ["LIN"] if active else ["LIN"] * 4),
                f"unexpected Shared texture layouts: {layouts}")
        return {f"{row[0]}.{label}_us": float(v) for row in rows
                for label, v in zip(("sample", "upload", "patch", "read"), row[1:])}

    expected = (("restore", 2560, 1440, 9), ("wide", 3840, 2160, 4)) if case == "restore" else (
        ("readonly", 2560, 1440, 24), ("writing", 2560, 1440, 24))
    sysmem = case == "restore" and active
    metrics = {}
    require(len(text.splitlines()) == len(expected), "incomplete attachment probe")
    for line, (name, w, h, draws) in zip(text.splitlines(), expected):
        prefix = (f"PASS {name} {w}x{h} draws={draws} pixels={w*h} "
                  f"gmem={0 if sysmem else 9} sysmem={9 if sysmem else 0} median_us=")
        require(line.startswith(prefix), f"unexpected pixel count or render path: {line}")
        metrics[name + "_us"] = float(line[len(prefix):])
    return metrics


def trace_check(case, active, path):
    # Each measured pass is repeated nine times. Exclude the seed pass, compute
    # readback and binning. The logical Store remains in effect across passes.
    passes = [p for _, rows in batches(path) for p in rows if p[0] in (1, 2) and p[5] > 1]
    if case == "sparse":
        require(len(passes) == 9 and all(p[0] == 1 and p[7] == (4 if active else 15) for p in passes),
                "wrong sparse tile inventory")
    elif case == "depth":
        require(len(passes) == 18, "missing depth control")
        for i, p in enumerate(passes):
            flags = p[8]
            require(p[0] == 1 and flags & 64 and flags & 2 and bool(flags & 128) == (not active or i >= 9),
                    f"depth load, LRZ or tile-store mismatch at pass {i}: {flags}")
    else:
        require(len(passes) == 18 and all(p[0] == (2 if active else 1) and
                p[7] == (0 if active else 45 if i < 9 else 68) for i, p in enumerate(passes)),
                "wrong high-restore route")


def measure(out, report, execute, prefix, remote):
    report["meta"]["profile"] = "a829-memory-v1"
    report["samples"] = {}
    for case, (switch, cmd) in CASES.items():
        samples = report["samples"][case] = []
        # A/B timings first. A second run of each route collects only the
        # structural evidence, not a throughput sample.
        for i, active in enumerate((0, 1, 1, 0) if case == "texture" else (0, 1, 1, 0, 0, 1)):
            trace = i >= 4
            label = f"{case}-{i}-{active}"
            env = f"NM_GPU_TIMESTAMPS=1 {switch}={1-active if case == 'depth' else active}"
            if case == "texture":
                env += " NATIVE_METAL_LOG_TEX_LAYOUT=1"
            if trace:
                env += ' NATIVE_METAL_PROFILE_PASSES=diagnose TMPDIR="$PWD/"'

            def verify(text, err):
                values = readback(case, active, text, err)
                require(all(v > 0 for v in values.values()), "invalid measurement")
                if trace:
                    path = out / (label + ".trace")
                    remote(prefix + 'cat nm-gpu-*.trace && rm nm-gpu-*.trace', log=path)
                    trace_check(case, active, path)
                else:
                    samples.append(dict(active=active, metrics=values))

            execute(label, cmd, env, verify)
        for metric in samples[0]["metrics"]:
            a, b = [median(s["metrics"][metric] for s in samples if s["active"] == mode) for mode in (0, 1)]
            key = f"{case}.{metric}"
            report["metrics"].update({key + ".A": a, key + ".B": b, key + ".change_pct": 100 * (b/a - 1)})
