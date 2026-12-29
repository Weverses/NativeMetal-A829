# SPDX-License-Identifier: MIT
"""Build the AIR checks against the exact Mesa and AIR archives of a bundle."""
import shlex
import subprocess
from pathlib import Path


def compile_test(build, source, target):
    records = (build / "logs/objects.txt").read_text().split("\0")
    args = next(shlex.split(row.split(" -c ")[0]) for row in records if "air_to_nir_cabi.cpp" in row)
    libs = Path("tools/build-bundle").read_text().split("MESA_LIBS=(", 1)[1].split(")", 1)[0].split()
    subprocess.run([*args, "-O1", "-fexceptions", "-Wno-deprecated-declarations",
                    Path("cpp/air-to-nir/tests") / (source + ".cpp"), build / "lib/libair_to_nir.a",
                    *(build / "mesa-build" / lib for lib in libs), "-lz", "-o", target], check=True)
