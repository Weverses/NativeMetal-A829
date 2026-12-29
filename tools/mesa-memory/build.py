#!/usr/bin/env python3
"""Build the OPD2515 memory probe in a tools/build-bundle output directory."""
from pathlib import Path
import json
import shlex
import struct
import subprocess
import sys

here = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
build = (out / "mesa-build").resolve()
commands = json.loads((build / "compile_commands.json").read_text())
command = next(c["command"] for c in commands if c["file"].endswith("/ir3_liveness.c"))
# Reuse the exact Mesa header layout, platform definitions and target.
args = shlex.split(command)
obj = out / "probe.o"
subprocess.run([*args[:args.index("-MD")], "-c", here / "probe.c", "-o", obj], cwd=build, check=True)
script = (here.parent / "build-bundle").read_text()
libs = script.split("MESA_LIBS=(", 1)[1].split(")", 1)[0].split()
exe = out / "probe"
subprocess.run(["xcrun", "clang++", "-target", "arm64e-apple-macos27.0",
                "-isysroot", args[args.index("-isysroot") + 1], obj,
                *(build / lib for lib in libs), "-lz", "-o", exe], check=True)
# Like the bundle, use the tablet's arm64e USR00 ABI and 4 KiB signing pages.
with exe.open("r+b") as f:
    magic, cpu, subtype = struct.unpack("<III", f.read(12))
    if (magic, cpu) != (0xfeedfacf, 0x0100000c) or subtype not in (0x80000002, 0x81000002):
        raise SystemExit("expected a thin arm64e executable")
    f.seek(8)
    f.write(struct.pack("<I", 0x80000002))
subprocess.run(["codesign", "-f", "-s", "-", "--pagesize", "4096", exe], check=True)
subprocess.run(["codesign", "--verify", "--strict", exe], check=True)
