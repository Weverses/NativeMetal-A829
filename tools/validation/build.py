# SPDX-License-Identifier: MIT
"""Compile probes before taking the tablet lease."""
import concurrent.futures
import shutil
import struct
import subprocess as sp
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
ROOT = TOOLS.parent
COMMON = {
    "graphics": TOOLS / "nm-gpubench/nm_gpubench.mm",
    "mrt": TOOLS / "nm-gpubench/tests/mrt_feedback.mm",
    "alias": TOOLS / "alias/alias.mm",
    "coherence": TOOLS / "alias/coherence.mm",
    "filters": TOOLS / "loops/borders.mm",
    **{name: HERE / "cases" / (name + ".mm") for name in
       ("texture", "trav", "views", "pairs", "big", "ci")},
}
REFERENCE = {s.stem: s for s in (HERE / "apple7").glob("*.mm")}
TABLET = {name: HERE / "cases" / (name + ".mm") for name in ("barrier", "corpus", "smoke")}


TUNING = {
    "mrt": COMMON["mrt"], "filters": COMMON["filters"],
    "page_hazards": HERE / "cases/page_hazards.mm",
    "constant_window": TOOLS / "nm-gpubench/tests/constant_window.mm",
    "half_select": TOOLS / "nm-gpubench/tests/half_select.mm",
    "fetch_window": TOOLS / "nm-gpubench/tests/fetch_window.mm",
    "fbd_reuse": TOOLS / "nm-gpubench/tests/fbd_reuse.mm",
}


MEMORY = {name: TOOLS / "nm-gpubench/tests" / (name + ".mm")
          for name in ("attachment_traffic", "sparse_tiles", "sample_ubwc")}


def sign(path):
    # UniXNU uses the arm64e USR00 ABI and 4 KiB signing pages.
    with path.open("r+b") as f:
        magic, cpu, subtype = struct.unpack("<III", f.read(12))
        if (magic, cpu) != (0xfeedfacf, 0x0100000c) or subtype not in (0x80000002, 0x81000002):
            raise ValueError(f"Not a thin arm64e executable: {path}")
        f.seek(8)
        f.write(struct.pack("<I", 0x80000002))
    sp.run(["codesign", "-fs", "-", "--pagesize", "4096", "--identifier",
            "local.nm.validate." + path.name, path], check=True)
    sp.run(["codesign", "--verify", "--strict", path], check=True)


def build_probes(out, tablet, board=None):
    sources = COMMON | TABLET if tablet else COMMON | REFERENCE
    if tablet:
        sources["resize"] = board / "tests/desktop_resize.mm"

    compile_probes(out, tablet, sources)
    shutil.copyfile(HERE / "cases/views.metal", out / "views.metal")


def compile_probes(out, tablet, sources):
    out.mkdir(parents=True, exist_ok=True)

    def compile_one(item):
        name, src = item
        target = out / name
        flags = ["-target", "arm64e-apple-macos27.0", "-include", HERE / "driver.h"] if tablet else []
        frameworks = ["Foundation", "Metal", "IOSurface"]
        if tablet:
            frameworks.append("IOKit")
        if name in ("fbd_reuse", "attachment_traffic", "tail_fetch"):
            flags.extend(["-Ischema/include", "-Icpp/pm4-a740/include", "-Icpp/pm4-a8xx/include"])
        if name in ("alias", "pairs"):
            frameworks.extend(["MetalPerformanceShaders", "MetalPerformanceShadersGraph"])
        if name == "ci":
            frameworks.extend(["CoreImage", "CoreGraphics"])
        sp.run(["xcrun", "--sdk", "macosx", "clang++", "-std=c++20", "-O2", "-fobjc-arc",
                "-Wno-deprecated-declarations", "-Icpp/air-to-nir/include", *flags, src,
                *(arg for fw in frameworks for arg in ("-framework", fw)), "-o", target], check=True)
        if tablet:
            sign(target)

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(compile_one, sources.items()))
    if "filters" in sources:
        shutil.copyfile(TOOLS / "loops/borders.metal", out / "borders.metal")
