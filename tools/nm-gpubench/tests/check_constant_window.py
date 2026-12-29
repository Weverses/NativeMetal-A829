#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""From the driver checkout: python3 tools/nm-gpubench/tests/check_constant_window.py build/out"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "validation"))
from air import compile_test


def main(build):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        bench = ["xcrun", "--sdk", "macosx", "clang++", "-std=c++20", "-O2", "-fobjc-arc",
                 "-framework", "Foundation", "-framework", "Metal", HERE / "constant_window.mm"]
        subprocess.run([*bench, "-o", work / "oracle"], check=True)
        subprocess.run([work / "oracle"], check=True)
        subprocess.run([*bench, "-DNM_FETCH_SAVE_LIBRARY", "-o", work / "export"], check=True)
        lib = work / "cases.metallib"
        subprocess.run([work / "export", lib], check=True)
        checker = work / "check"
        compile_test(build, "test_air_constant_window", checker)
        for mode in ("0", "1", "guarded"):
            (work / mode).mkdir()
            env = dict(os.environ, NM_AIR_CONST_WINDOWS="0" if mode == "0" else "1",
                       NM_AIR_GUARDED_WINDOWS="0", NATIVE_METAL_BINDLESS_SAFE="0")
            if mode == "guarded":
                del env["NM_AIR_GUARDED_WINDOWS"]  # A829 default
            subprocess.run([checker, lib, work / "cache", work / mode], env=env, check=True)
        differences = sorted(p.name for p in (work / "0").iterdir()
                             if p.read_bytes() != (work / "1" / p.name).read_bytes())
        if differences != ["window"]:
            raise SystemExit(f"Unexpected set of changed shaders: {differences}")
        guarded = sorted(p.name for p in (work / "1").iterdir()
                         if p.read_bytes() != (work / "guarded" / p.name).read_bytes())
        if guarded != ["guarded_window"]:
            raise SystemExit(f"Unexpected set of guarded shaders: {guarded}")
        print("PASS: only the bounded windows changed code under their respective policies")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
