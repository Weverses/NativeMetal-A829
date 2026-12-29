#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Host tests of the Adreno 8xx emitter and of the parts of the Metal front end that need no Apple framework.

The rule tests run once for each switch: a switch is read once in a process. $CXX chooses the compiler (g++).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# mode of a8xx_perf_rules_test, environment
RULES = [
    ("on", ""),
    ("off", "NATIVE_METAL_A840_SMALL_PASS_PIXELS=0 NATIVE_METAL_DISABLE_FAST_SYNC=1 "
            "NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1 NATIVE_METAL_DISABLE_LRZ=1 "
            "NATIVE_METAL_DISABLE_A840_SYSMEM_CLEAR_AREA=1 NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1 "
            "NATIVE_METAL_A840_SYSMEM_FIRST=0"),
    ("comp-off", "NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1"),
    ("lrz-off", "NATIVE_METAL_DISABLE_LRZ=1"),
    ("clear-off", "NATIVE_METAL_DISABLE_A840_SYSMEM_CLEAR_AREA=1"),
    ("clip-off", "NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP=1"),
    ("fsync-on", "NATIVE_METAL_ENABLE_FAST_SYNC=1"),
    ("fsync-refused", "NATIVE_METAL_ENABLE_FAST_SYNC=1 NATIVE_METAL_DISABLE_FAST_SYNC=1"),
    ("fsync-off", "NATIVE_METAL_DISABLE_FAST_SYNC=1"),
    ("fbd-all", "NATIVE_METAL_FB_FETCH_DRAIN=2"),
    ("fbd-ref", "NATIVE_METAL_A829_FBD_REUSE=0"),
    ("fbd-reuse", ""),
    ("cost-off", "NATIVE_METAL_A829_GMEM_COST=0"),
    ("cost-on", ""),
    ("fbd-spm", "NATIVE_METAL_FB_FETCH_SPM=1"),
    ("first-2", "NATIVE_METAL_A840_SYSMEM_FIRST=2"),
    ("present-on", ""),
    ("present-off", "NATIVE_METAL_DISABLE_PRESENT_SHORT=1"),
    ("profext-on", "NATIVE_METAL_PROFILE_PASSES_EXT=1"),
    ("profext-off", ""),
    ("prof-on", "NATIVE_METAL_PROFILE_PASSES_EXT=1"),
    ("prof-on", "NATIVE_METAL_PROFILE_PASSES=diagnose"),
    ("ccuguard-on", ""),
    ("ccuguard-off", "NATIVE_METAL_DISABLE_CCU_GUARD=1"),
    ("genclear-off", ""),
    ("genclear-on", "NATIVE_METAL_GENERIC_CLEAR=1"),
    ("unmrt-off", "NATIVE_METAL_UNBOUND_MRT=0"),
    ("unmrt-on", ""),
    ("bsafe-off", ""),
    ("bsafe-on", "NATIVE_METAL_BINDLESS_SAFE=1"),
    ("b2t", ""),
    ("b2t", "NM_A840_UBWC_MIP=0"),
    ("dsmips", ""),
    ("dsmips", "NATIVE_METAL_A840_SMALL_PASS_PIXELS=0 NATIVE_METAL_A840_SYSMEM_FIRST=0"),
    ("copyfmt", ""),
    ("layered", ""),
    ("vstep", ""),
    ("msaa", ""),
    ("blinv", ""),
    ("blinv-change", "NM_A840_BINDLESS_INVALIDATE=1"),
    ("blinv-off", "NM_A840_BINDLESS_INVALIDATE=0"),
    ("times", ""),
    ("perfctr-on", ""),
    ("perfctr-off", "NM_A840_PERFCTR=0"),
    ("prefix-off", "NATIVE_METAL_A829_LRZ_PREFIX=0"),
    ("prefix-on", ""),
    ("tail-cost", ""),
    ("tail-lrz-off", "NATIVE_METAL_A829_TAIL_LRZ=0 NM_A829_TAIL_FETCH=0"),
    ("tail-lrz-sys", "NATIVE_METAL_A829_TAIL_LRZ=1 NM_A829_TAIL_FETCH=0"),
    ("tail-lrz-gmem", "NATIVE_METAL_A829_TAIL_LRZ=1 NM_A829_TAIL_FETCH=1"),
    ("prefix-off", "NATIVE_METAL_A829_LRZ_PREFIX=1 NATIVE_METAL_DISABLE_LRZ=1"),
    ("gmemlrz-on", ""),
    ("gmemlrz-off", "NM_A840_GMEM_LRZ=0"),
]


def run_a8xx_tests(root: Path) -> None:
    a7, a8 = root / "cpp/pm4-a740", root / "cpp/pm4-a8xx"
    cxx = [
        os.environ.get("CXX", "g++"), "-std=c++20", "-O1", "-Wall", "-Wextra", "-Wno-missing-field-initializers", "-Werror",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=undefined",
        f"-I{root / 'schema/include'}", f"-I{a7 / 'include'}", f"-I{a7 / 'third_party/mesa-registers/generated'}",
        f"-I{a8 / 'include'}", f"-I{root / 'cpp/pm4-a830/include'}",
    ]
    sources = [*sorted((a7 / "src").glob("*.cpp")), *sorted((a8 / "src").glob("*.cpp")),
               root / "cpp/pm4-a830/src/descriptors_a830.cpp"]
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        out = Path(td)

        def compile_one(src: Path) -> Path:
            obj = out / f"{src.stem}.o"
            subprocess.run([*cxx, "-c", str(src), "-o", str(obj)], check=True)
            return obj

        tests = [a8 / ("tests/path_schedule_test.cpp" if t == "path_schedule" else f"tests/a8xx_{t}_test.cpp") for t in ("desc_route", "pipe_limits", "gl_raster", "context_bunch", "path_schedule", "perf_rules")]
        objects = [str(o) for o in pool.map(compile_one, sources)]
        for src, obj in zip(tests, pool.map(compile_one, tests)):
            subprocess.run([*cxx, *objects, str(obj), "-o", str(out / src.stem)], check=True)

        fronts = sorted((root / "objc/NativeAdrenoMetalV2/tests").glob("*.cpp"))
        fronts += (root / "tools/nm-gpubench/tests").glob("*_test.cpp")
        list(pool.map(lambda s: subprocess.run([*cxx, str(s), "-o", str(out / s.stem)], check=True), fronts))

        def start(name: str, *args: str, env: str = "") -> None:
            extra = dict(kv.split("=", 1) for kv in env.split())
            subprocess.run([str(out / name), *args], check=True, env={**os.environ, **extra}, cwd=out)

        start("a8xx_desc_route_test", os.devnull)
        start("a8xx_pipe_limits_test")
        start("a8xx_gl_raster_test")
        start("a8xx_context_bunch_test")
        start("path_schedule_test")
        for mode, env in RULES:
            start("a8xx_perf_rules_test", mode, env=env)
        for src in fronts:
            start(src.stem)
    print(f"PASS: Adreno 8xx emitter ({len(RULES)} rule runs) and {len(fronts)} front-end host tests")


if __name__ == "__main__":
    run_a8xx_tests(Path(__file__).resolve().parents[1])
