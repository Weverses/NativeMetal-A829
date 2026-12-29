# SPDX-License-Identifier: MIT
"""Local CPU/compiler gates and independent Metal reference executions."""
import os
import subprocess as sp
import sys
import time

from air import compile_test
from build import ROOT, TOOLS, build_probes
from checks import CASES, check, require, save


def run_local(build, folder, report):
    def run(name, cmd, cwd=ROOT, env=None):
        log = folder / (name + ".log")
        phase = dict(name=name, result="FAIL")
        start = time.monotonic()
        try:
            with log.open("w") as f, log.with_suffix(".err").open("w") as stderr:
                sp.run(cmd, stdout=f, stderr=stderr if report["target"] == "reference" else sp.STDOUT, check=True, cwd=cwd, env=env, timeout=600)
            report["metrics"].update(check(name, log.read_text(errors="replace")))
            phase["result"] = "PASS"
            print("PASS", name, flush=True)
        finally:
            phase["duration_s"] = time.monotonic() - start
            report["phases"].append(phase)
            save(folder, report)

    if report["target"] == "reference":
        out = build / "reference"
        build_probes(out, False)
        for name in ("mrt", "ci", "texture", "trav", "alias", "views", "filters", "pairs",
                     "big", "graphics", "amptst", "tiletst", "m4tst"):
            run(name, [out / name, *CASES.get(name, [])], cwd=out)
        return

    for name in ("test_air_v6_unit", "test_air_barycentric", "test_air_exec"):
        target = build / name
        compile_test(build, name, target)
        run(name, [target])
    sp.run([sys.executable, TOOLS / "mesa-memory/build.py", build], check=True)
    for name in ("nir", "nir-local", "ir3"):
        run(name, [build / "probe", name])
    env = dict(os.environ, CARGO_HOME=str(build / "cargo-home"), CARGO_PROFILE_TEST_DEBUG="0",
               CARGO_INCREMENTAL="0", PATH=str(build / "tools/rust/bin") + os.pathsep + os.environ["PATH"])
    run("ubwc", ["cargo", "test", "--locked", "--offline", "--target-dir", build / "rust-host",
                 "-p", "native-metal-v2-ffi", "resize_ubwc_excludes_views_and_leases_and_keeps_capacity"], env=env)
    run("emitter", [sys.executable, TOOLS / "run_a8xx_tests.py"])
