# SPDX-License-Identifier: MIT
"""Acceptance uses output data and inventories, never a zero exit code alone."""
import json
import math
import re
from pathlib import Path

GRAPHICS = {"pass_fusion_plain_1k", "fetch_blend_heavy", "blur_chain_offscreen",
            "pass_fusion_matrix", "optc_boundary_sentinel", "optc_rt_sentinel",
            "fetch_blend_order", "mipcheck", "depthholes", "bccopy"}
COUNTS = {"alias": 7, "views": 10, "pairs": 52, "filters": 30, "big": 11}
CASES = {
    "graphics": ["--warmup", "5", "--iters", "12"],
    "mrt": [], "texture": [], "trav": [], "alias": [], "views": ["views.metal"],
    "filters": ["borders.metal"], "big": [], "pairs": [], "ci": [], "coherence": [],
}
LIBRARIES = [
    "/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/Resources/SkyLightShaders.air64.metallib",
    "/System/Library/PrivateFrameworks/RenderBox.framework/Versions/A/Resources/default.metallib",
    *[f"/System/Library/Frameworks/{name}.framework/Versions/A/Resources/default.metallib"
      for name in ("QuartzCore", "CoreImage", "Metal", "VideoToolbox", "Vision")],
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(name, text):
    require(text.strip() and "FAIL" not in text, f"{name}: missing output or explicit failure")
    metrics = {}
    def metric(key, value):
        v = float(value)
        require(math.isfinite(v) and v > 0, f"{key}: invalid time or size")
        metrics[key] = v

    if name == "test_air_exec":
        require(len(re.findall(r"^\[PASS\] .*: [1-9]\d* checks, 0 failed", text, re.M)) >= 22,
                "incomplete AIR execution checks")
    elif name in ("emitter", "test_air_v6_unit", "test_air_barycentric", "ubwc", "amptst", "tiletst", "m4tst"):
        markers = {
            "emitter": ["PASS: Adreno 8xx emitter", "front-end host tests"],
            "test_air_v6_unit": ["test_air_v6_unit: failures=0", "[PASS] v118"],
            "test_air_barycentric": ["test_air_barycentric: PASS"],
            "ubwc": ["resize_ubwc_excludes_views_and_leases_and_keeps_capacity ... ok", "1 passed; 0 failed"],
            "amptst": ["correct=18760/18760"], "tiletst": ["correct=2345/2345"],
            "m4tst": ["pass 0: 3,4 -> 13,19,37", "pass 1: 4,5 -> 15,21,41"],
        }
        require(all(m in text for m in markers[name]), name + ": incomplete or invalid results")
    elif name == "graphics":
        data = json.loads(text)
        rows = data["scenarios"]
        require(data["tool"] == "nm-gpubench" and data["all_pass"] is True and
                len(rows) == len(GRAPHICS) and {r["name"] for r in rows} == GRAPHICS and
                all(r["pass"] is True for r in rows), "incomplete or incorrect graphics run")
        for row in rows:
            if row["name"] in ("pass_fusion_plain_1k", "fetch_blend_heavy", "blur_chain_offscreen"):
                require(row["timed"] and row["n"] == 12 and data["config"]["warmup"] == 5,
                        "graphics sampling changed")
                for stat in ("p50", "p95"):
                    metric(row["name"] + "." + stat + "_ms", row["wall_ms"][stat])
    elif name in COUNTS:
        require(len(re.findall("^PASS ", text, re.M)) == COUNTS[name], f"{name}: incomplete cases")
    elif name.startswith("constant-window-"):
        expected = [f"PASS window trips={n} offset={offset} pixels=32768"
                    for n, offset in ((0, 0), (1, 0), (17, 0), (63, 256))]
        require(text.splitlines() == expected, "missing or incorrect constant window readback")
    elif name == "page_hazards":
        require(text.strip() == "PASS page hazards: 65536 bytes, 8 pages, RAW/WAR/WAW", "incomplete blit readback")
    elif name == "texture":
        require("bad=0/262144" in text, "mixed texture/buffer readback")
    elif name == "trav":
        lines = re.findall(r"^group=(\d+) rays=90240 bad hit=0 visits=0 dist=0 seed=0$", text, re.M)
        require(lines == ["32", "64", "128", "256", "512", "1024"], "missing traversal results")
    elif name == "ci":
        require(all(f"{s}: 16384/16384" in text for s in ("plain", "CIKL")), "Core Image pixels")
    elif name == "coherence":
        require("PASS words=3996096000 wrong=0 errors=0 skipped=0" in text, "incomplete coherence oracle")
    elif name == "resize":
        for item in ("pairs=128", "restore=64", "attachments=8", "grow=42", "medium=42"):
            require("PASS " + item in text, "missing desktop check " + item)
        for stage in ("allocation", "restore"):
            m = re.search(stage + r"_us n=\d+ p50=([\d.]+) p95=([\d.]+)", text)
            require(m, "missing desktop timing")
            metric(stage + ".p50_us", m[1])
            metric(stage + ".p95_us", m[2])
    elif name in ("mrt", "mrt-sysmem"):
        m = re.search(r"1024x768 mrt=4 draws=256 layers=3 steps=128 median=([\d.]+) ms .*wrong=0$", text, re.M)
        require(m, "MRT readback missing")
        metric(name + ".median_ms", m[1])
    elif name == "barrier":
        for mode in ("serial", "scope"):
            m = re.search("mode=" + mode + r" p50_us=([\d.]+) p95_us=([\d.]+) .* checked=573440", text)
            require(m, "missing dependency chain " + mode)
            metric(mode + ".p50_us", m[1])
            metric(mode + ".p95_us", m[2])
    elif name == "corpus":
        m = re.search(r"total=(\d+) compiled=(\d+) peak_bytes=(\d+) compile_ms=([\d.]+)", text)
        require(m and int(m[1]) == 450 and 429 <= int(m[2]) <= 450, "26C5035r corpus coverage changed")
        metric("corpus.peak_MiB", int(m[3]) / 1048576)
        metric("corpus.compile_ms", m[4])
    elif name in ("nir", "nir-local", "ir3"):
        m = re.search(r"start_bytes=(\d+) peak_bytes=(\d+)", text)
        require(m and 0 <= int(m[2]) - int(m[1]) < 32 * 1048576, name + " RSS budget")
        metric(name + ".peak_MiB", int(m[2]) / 1048576)
    elif name.startswith(("smoke-", "prime-", "replay-")):
        require("PASS " + name.split("-", 1)[1] in text.splitlines(), "smoke result missing")
    else:
        raise ValueError("unknown test " + name)
    return metrics


def corpus_failures(log, compiled):
    # 26C5035r: library path, NmAirStatus, function. An equal failure
    # count is not sufficient; known limitations may disappear, not move.
    known = set(Path(__file__).with_name("corpus-26C5035r.txt").read_text().splitlines())
    failures = sorted(line[8:] for line in log.splitlines() if line.startswith("REFUSED "))
    require(len(failures) == 450 - compiled == len(set(failures)), "incomplete refusal inventory")
    unexpected = set(failures) - known
    require(not unexpected, "new compiler refusals: " + ", ".join(sorted(unexpected)))
    return failures


def quiet_start(pre):
    return not pre["bg_noise_detected"] and pre["gpu_busy_pct"] <= 10


def save(folder, report):
    data = json.dumps(report, indent=2, allow_nan=False)
    (folder / "report.json").write_text(data + "\n")
    lines = [f'# {report["target"]} · {report["result"]}', '',
             ("Test source: " if report["target"] == "reference" else "Driver: ") + report["source"], '', '| Check | Result | Seconds |', '|---|---|---:|']
    if "meta" in report:
        pre = report["meta"]["preconditions"]
        status = "eligible for paired checks" if quiet_start(pre) else "excluded: background activity"
        lines[3:3] = ["", f'Timing: {status}. Start: GPU {pre["gpu_busy_pct"]}%, '
                      f'TSENS {pre["start_tsens_max_c"]} °C, DDR {pre["ddr_kbps"]} kbps.']
    for test in report["phases"]:
        n = test["name"]
        lines.append(f'| [{n}]({n}.log) | {test["result"]} | {test["duration_s"]:.3f} |')
    lines += ['', '| Metric | Value |', '|---|---:|']
    lines += [f'| {k} | {v:.4f} |' for k, v in report["metrics"].items()]
    if "corpus" in report:
        lines += ["", "System compiler corpus (compiled/attempted): " + report["corpus"],
                  "[Known refusals by function and status](corpus.err)"]
    if report["target"].startswith("OPD2515"):
        lines += ["", "GPU health: " + " · ".join(f"[{tag}]({tag}.md)" for tag in
                  ("pre", "after-render", "after-compute", "post") if (folder / (tag + ".md")).exists())]
    if "error" in report:
        lines += ["", report["error"]]
    (folder / "report.md").write_text("\n".join(lines) + "\n")
