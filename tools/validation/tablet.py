# SPDX-License-Identifier: MIT
"""A signed, process-local trial on OPD2515; the system plugin is not replaced."""
import io
import os
import re
import shlex
import subprocess as sp
import sys
import tarfile
import time
from pathlib import Path

from build import HERE, COMMON, TABLET, TUNING, MEMORY
from checks import CASES, LIBRARIES, check, corpus_failures, require, save

BUNDLE = "NMAdrenoMetal.bundle"
IDENTITY = """set -e
sysctl -n kern.opd2515.build_info | tr ' ' '\\n' | grep -E '^(model|boot|build_id|fw_slot)='
sw_vers -buildVersion
sysctl -n kern.bootargs | tr ' ' '\\n' | grep -E '^(agx-|opd-npu|nm-[a-z])' || :
for app in WindowServer Dock Finder; do pgrep -x "$app"; done"""
SSH = ["ssh", "-o", "ControlPath=" + os.getenv("OPD_SSH_CONTROL", f"/tmp/nm-a829-link-{os.getuid()}/cm"),
       "-o", "ControlMaster=no", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "tablet"]


def remote(command, timeout=20, data=None, log=None):
    p = sp.run([*SSH, command], input=data, capture_output=True, timeout=timeout)
    if log:
        log.write_bytes(p.stdout)
        log.with_suffix(".err").write_bytes(p.stderr)
    if p.returncode:
        raise RuntimeError(f"remote exit {p.returncode}: " + (p.stdout[-240:] + p.stderr[-400:]).decode(errors="replace"))
    return p.stdout.decode().strip()


def health(board, out, tag):
    summary = out / (tag + ".md")
    sp.run([sys.executable, "scripts/usb_console.py", "--port", os.environ.get("OPD_SERIAL_PORT", "/dev/cu.usbmodemOPD25151"),
            "--wait", "4", "--strict-exit", "--script", HERE / "health.steps",
            "--log", out / (tag + ".log"), "--summary-out", summary],
           timeout=35, cwd=board, check=True, stdout=sp.DEVNULL, stderr=sp.PIPE)
    text = summary.read_text()
    snap = next(l for l in reversed(text.splitlines()) if "[sys] snap:" in l)
    gpu = next(l for l in reversed(text.splitlines()) if "[gpu] up=" in l)
    s = dict(re.findall(r"(\w+)=([^\s`]+)", snap))
    require("chip=0x44030a20 " in gpu and "lost=0 " in gpu and int(s["smmu_err"]) == 0
            and int(s["cb0_fsr"], 0) == 0, f"GPU unhealthy: {gpu} {snap}")
    require(not re.search(r"(?:lost|smmu_err)=[1-9]|cb0_fsr=0x0*[1-9a-f]|fault_mask=0x0*[1-9a-f]", text),
            f"GPU fault in {summary}")
    return s


def preconditions(s):
    pm, thermal, ddr = map(int, remote("sysctl -n kern.opd2515.power_mode kern.opd2515.thermal_profile kern.opd2515.ddr_auto").splitlines())
    noise = float(remote("""ps -A -o %cpu,comm | awk '/mdworker|mds_stores|photoanalysisd|mediaanalysisd|corespotlightd/ {a+=$1} END {print a+0}'"""))
    return dict(gpu_busy_pct=int(s["gpu_busy_pct"]), bg_noise_detected=noise > 10, gpu_dcvs=int(s["gpu_dcvs"]),
                gpu_ifpc=int(s["gpu_ifpc"].split("/")[0]), ddr_auto=ddr, freq_gov=int(s["gov"]), power_mode=pm,
                thermal_profile=thermal, start_tsens_max_c=float(s["tsens_max_c"]), bl_pct=int(s["bl_pct"]),
                chg_susp=int(s["chg_susp"]), ddr_kbps=int(s["ddr_kbps"]), sample_on_spike=False)


def stage(build, directory, receipt, tuning=False, *, memory=False):
    files = io.BytesIO()
    if memory:
        kit, names = build / "memory", list(MEMORY)
    elif tuning:
        kit, names = build / "tuning", [*TUNING, "borders.metal"]
    else:
        kit, names = build / "tablet", [*COMMON, *TABLET, "resize", "views.metal", "borders.metal"]
    with tarfile.open(fileobj=files, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in names:
            tar.add(kit / name, arcname=name)
        tar.add(build / BUNDLE, arcname=BUNDLE)
        if not tuning and not memory:
            tar.add(build / "probe", arcname="probe")
            names.append("probe")
    result = remote(f"""set -e
cd {directory}
tar xf -
for f in {BUNDLE} {' '.join(n for n in names if not n.endswith('.metal'))}; do codesign --verify --strict "$f"; done
codesign -dvvv {BUNDLE} 2>&1 | grep '^CDHash='""", timeout=70, data=files.getvalue())
    require(result == "CDHash=" + receipt["cdhash"], "tablet signature does not match the build receipt")


def run(board, build, out, report, tuning=False, *, memory=False):
    require(os.environ.get("OPD_LEASE_MODE") == "exclusive-ui", "use the board's exclusive-ui lease")
    identity = remote(IDENTITY)
    require("model=OPD2515" in identity.splitlines() and "build_id=" in identity, "not OPD2515")
    require("26C5035r" in identity.splitlines(), "no compiler corpus baseline for this OS build")
    require("nm-tl=" not in identity, "boot profiling enabled; unsuitable for timing")
    receipt = report["receipt"]
    start = health(board, out, "pre")
    report["meta"] = dict(build_info=identity.rsplit("\n", 3)[0], preconditions=preconditions(start),
                          profile="opd2515-gpu-v1", desktop_pids=identity.splitlines()[-3:])
    require(int(start["press"]) == 0, "thermal pressure at start")
    directory = remote("mktemp -d /private/tmp/nm-validation.XXXXXXXX")
    require(re.fullmatch(r"/private/tmp/nm-validation\.[a-zA-Z0-9]{8}", directory), "unexpected staging directory")
    prefix = (f'cd {directory} && export OPD_BUNDLE="$PWD/{BUNDLE}" NM_NPU_OFFLOAD=0 '
              'NATIVE_METAL_DISABLE_DISK_CACHE=1 NATIVE_METAL_DISABLE_SEED_CACHE=1 && ')
    def execute(name, cmd, env="", verify=None):
        log = out / (name + ".log")
        phase = dict(name=name, result="FAIL")
        t = time.monotonic()
        try:
            text = remote(prefix + env + " perl -e 'alarm 170; exec @ARGV' " + shlex.join(cmd), timeout=185, log=log)
            if cmd[0] != "./probe":
                require("test driver=" + directory + "/" + BUNDLE in log.with_suffix(".err").read_text(errors="replace"),
                        f"{name}: wrong driver image")
            if verify:
                verify(text, log.with_suffix(".err").read_text(errors="replace"))
            else:
                report["metrics"].update(check(name, text))
            if name == "corpus":
                total, compiled = re.search(r"total=(\d+) compiled=(\d+)", text).groups()
                report["corpus"] = compiled + "/" + total
                report["refused"] = corpus_failures(log.with_suffix(".err").read_text(errors="replace"), int(compiled))
            phase["result"] = "PASS"
            print("PASS", name, flush=True)
        finally:
            phase["duration_s"] = time.monotonic() - t
            report["phases"].append(phase)
            save(out, report)

    try:
        stage(build, directory, receipt, tuning, memory=memory)
        if memory:
            from attachment_checks import measure
            measure(out, report, execute, prefix, remote)
            return
        if tuning:
            from tuning import measure
            execute("page_hazards", ["./page_hazards"])
            for mode in (0, 1):
                execute(f"constant-window-{mode}", ["./constant_window"], f"NM_AIR_CONST_WINDOWS={mode}")
            measure(out, report, directory, prefix, remote)
            return
        for name in ("nir", "nir-local", "ir3"):
            execute(name, ["./probe", name])
        for name in ("mrt", "resize", "graphics", "barrier", "mrt-sysmem"):
            program = "mrt" if name == "mrt-sysmem" else name
            execute(name, ["./" + program, *CASES.get(program, [])],
                    "NATIVE_METAL_FORCE_SYSMEM=1" if name == "mrt-sysmem" else "")
        health(board, out, "after-render")
        for name, args in CASES.items():
            if name not in ("mrt", "graphics"):
                execute(name, ["./" + name, *args])
        health(board, out, "after-compute")
        steps = [row.split("\t")[0] for row in remote(prefix + "./smoke --list").splitlines()]
        require(len(set(steps)) == len(steps) == 43, "wrong smoke inventory")
        for step in steps:
            require(re.fullmatch("[a-z0-9-]+", step), "unexpected smoke step")
            execute("smoke-" + step, ["./smoke", "--system", "--step", step])
        # Each call execs a fresh process. The second may only use the first
        # one's cached objects; both must produce all expected pixels.
        cache = f"NATIVE_METAL_DISABLE_DISK_CACHE=0 NATIVE_METAL_CACHE_DIR={directory}/air"
        for mode in ("prime", "replay"):
            for step in ("mip-write-switch", "mip-write-mixed", "threadgroup-layouts"):
                execute(mode + "-" + step, ["./smoke", "--system", "--step", step],
                        cache + " NATIVE_METAL_AIR_CACHE_ONLY=" + str(int(mode == "replay")))
        execute("corpus", ["./corpus", *LIBRARIES])
    finally:
        # Only this invocation's own mktemp directory, checked above.
        remote(f"rm -rf -- {directory}")
        health(board, out, "post")
        require(remote(IDENTITY) == identity, "desktop processes or kernel changed during validation")


if __name__ == "__main__":
    board, build, out = map(Path, sys.argv[1:4])
    tuning = sys.argv[4:] == ["tuning"]
    memory = sys.argv[4:] == ["memory"]
    receipt = dict(row.split("=", 1) for row in (build / "build.txt").read_text().splitlines())
    report = dict(target="OPD2515", source=receipt["source"], receipt=receipt, result="RUNNING", phases=[], metrics={})
    try:
        if tuning or memory:
            report["target"] = "OPD2515 " + sys.argv[4]
        run(board, build, out, report, tuning, memory=memory)
    except Exception as error:
        report.update(result="FAIL", error=str(error))
        raise
    else:
        report["result"] = "PASS"
    finally:
        save(out, report)
