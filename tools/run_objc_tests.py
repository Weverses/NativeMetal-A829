#!/usr/bin/env python3
"""Build and run the NativeAdrenoMetalV2 ObjC++ host runtime tests on macOS.

The test binary links:
  * `native-metal-v2-ffi` built with `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits),
  * the pm4-a740, pm4-a830 and pm4-a8xx sources,
  * NativeAdrenoMetalV2.mm compiled with `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1`,
  * objc/NativeAdrenoMetalV2/tests/nmv2_objc_runtime_test.mm,
against the host SDK's Metal.framework, so no Adreno hardware or kernel extension is needed.

With --mesa-src/--mesa-build (or NM_MESA_SRC/NM_MESA_BUILD, as for cpp/air-to-nir/tools/run_air_tests.py)
pointing at a host build of the pinned Mesa, cpp/air-to-nir is linked in instead and NM_V2_NO_AIR_COMPILER is not
defined, so the tests guarded by `#if !defined(NM_V2_NO_AIR_COMPILER)` (metallib loading, MTLCompiler requests)
run too. Those need the host's MTLCompiler service, so run them outside a sandbox that blocks it.

Environment:
  CARGO              cargo executable (default: `cargo` on PATH)
  CARGO_TARGET_DIR   reuse a cargo target dir (default: a temporary one)
  NM_V2_MOCK_DEVICE  a740 (default), a830/y900, a840, or the corresponding Gen8 chip ID.
                     A830 uses host-mock + a830-direct for its offscreen colour layout policy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PM4_SOURCES = (
    "cpp/pm4-a740/src/ib_writer.cpp",
    "cpp/pm4-a740/src/emitter.cpp",
    "cpp/pm4-a740/src/sysmem_3d.cpp",
    "cpp/pm4-a740/src/gmem_a740.cpp",
    "cpp/pm4-a740/src/ubwc_a740.cpp",
    "cpp/pm4-a740/src/descriptors_a740.cpp",
    "cpp/pm4-a830/src/descriptors_a830.cpp",
    "cpp/pm4-a830/src/pm4_a830.cpp",
    "cpp/pm4-a8xx/src/descriptors_a8xx.cpp",
    "cpp/pm4-a8xx/src/emitter_a8xx.cpp",
    "cpp/pm4-a8xx/src/gmem_a8xx.cpp",
    "cpp/pm4-a8xx/src/ib_writer_a8xx.cpp",
    "cpp/pm4-a8xx/src/sysmem_3d_a8xx.cpp",
)

AIR_SOURCES = (
    "mtlb_parser.cpp",
    "bitcode_reader.cpp",
    "air_metadata.cpp",
    "air_to_nir.cpp",
    "ir3_pipeline.cpp",
    "air_to_nir_cabi.cpp",
    "air_cache.cpp",
)

MESA_LIBS = (
    "src/freedreno/ir3/libfreedreno_ir3.a",
    "src/freedreno/isa/libir3encode.a",
    "src/freedreno/isa/libir3decode.a",
    "src/freedreno/common/libfreedreno_common.a",
    "src/compiler/nir/libnir.a",
    "src/compiler/isaspec/libisaspec.a",
    "src/compiler/libcompiler.a",
    "src/util/libmesa_util.a",
    "src/c11/impl/libmesa_util_c11.a",
    "src/util/libmesa_util_simd.a",
    "src/util/blake3/libblake3.a",
)


def compiler_tag(root: Path) -> str:
    """Match the tag input order of tools/test-a830-compiler."""
    files = [
        root / "tools/a830-build-config",
        *sorted(root.glob("patches/000[345678]-*.patch")),
        *sorted(root.glob("cpp/air-to-nir/src/*.cpp")),
        root / "cpp/compiler-shim/src/compiler_shim.cpp",
        *sorted(root.glob("cpp/air-to-nir/include/air_to_nir/*")),
    ]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def run(cmd: list[str], **kwargs) -> None:
    subprocess.run(cmd, check=True, **kwargs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-src", default=os.environ.get("NM_MESA_SRC", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("NM_MESA_BUILD", ""))
    args = ap.parse_args()
    with_air = bool(args.mesa_src or args.mesa_build)
    if with_air and (not args.mesa_src or not os.path.isfile(os.path.join(args.mesa_build, "src/compiler/nir/libnir.a"))):
        raise SystemExit("--mesa-src and --mesa-build must both point at a host Mesa build (src/compiler/nir/libnir.a)")

    if sys.platform != "darwin":
        print("SKIP: NativeAdrenoMetalV2 ObjC++ host runtime tests need macOS (Metal.framework)")
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    mock_dev = os.environ.get("NM_V2_MOCK_DEVICE") or "a740"
    a830 = mock_dev in ("a830", "y900", "0x44050000", "0x44050001")
    if not a830 and mock_dev not in ("a740", "a840", "0x44050a31"):
        raise SystemExit(f"Unknown NM_V2_MOCK_DEVICE={mock_dev!r}")
    # host-mock always selects MockXnuTransport, even with a830-direct.
    features = "host-mock,a830-direct" if a830 else "host-mock"
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        env = os.environ.copy()
        cargo_target = Path(env.get("CARGO_TARGET_DIR") or (td_path / "cargo-target"))
        env["CARGO_TARGET_DIR"] = str(cargo_target)

        run(
            [
                env.get("CARGO", "cargo"),
                "build",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "native-metal-v2-ffi",
                "--features",
                features,
            ],
            env=env,
        )
        ffi_a = cargo_target / "debug/libnative_metal_v2_ffi.a"
        if not ffi_a.is_file():
            raise SystemExit(f"Missing {ffi_a}")

        pm4_dir = repo_root / "cpp/pm4-a740"
        objc_dir = repo_root / "objc/NativeAdrenoMetalV2"
        clang = [
            "xcrun",
            "clang++",
            "-std=c++20",
            "-isysroot",
            sdk,
            "-Wall",
            "-Wextra",
            "-Wno-missing-field-initializers",
            "-Werror",
            "-DNM_V2_HOST_TEST=1",
            *([] if with_air else ["-DNM_V2_NO_AIR_COMPILER=1"]),
            f"-I{repo_root / 'schema/include'}",
            f"-I{pm4_dir / 'include'}",
            f"-I{repo_root / 'cpp/pm4-a830/include'}",
            f"-I{repo_root / 'cpp/pm4-a8xx/include'}",
            f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
            f"-I{objc_dir}",
            *([f"-I{repo_root / 'cpp/air-to-nir/include'}"] if with_air else []),
        ]
        objc_flags = ["-fobjc-arc", "-Wno-deprecated-declarations"]

        objs: list[str] = []
        for idx, src_rel in enumerate(PM4_SOURCES):
            src_path = repo_root / src_rel
            obj = td_path / f"pm4_{idx}_{src_path.stem}.o"
            run(clang + ["-c", str(src_path), "-o", str(obj)])
            objs.append(str(obj))
        for src in (objc_dir / "NativeAdrenoMetalV2.mm", objc_dir / "tests/nmv2_objc_runtime_test.mm"):
            obj = td_path / (src.stem + ".o")
            run(clang + objc_flags + ["-c", str(src), "-o", str(obj)])
            objs.append(str(obj))

        mesa_libs: list[str] = []
        if with_air:
            air_dir = repo_root / "cpp/air-to-nir"
            mesa_flags = [
                "xcrun", "clang++", "-std=c++20", "-isysroot", sdk, "-O1", "-g", "-Wall", "-Wextra",
                "-DHAVE_FUNC_ATTRIBUTE_PACKED=1", "-DNM_AIR_HAS_MESA=1", "-DNDEBUG",
                "-DNM_MESA_UNIFIED_VAR_COPIES=1", f'-DNM_ICELAND_BUILD_TAG="{compiler_tag(repo_root)}"',
                "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
                "-DHAVE_PTHREAD=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_STRUCT_TIMESPEC=1",
                f"-I{air_dir / 'include'}", f"-I{air_dir / 'src'}",
            ]
            for sub in ("include", "src", "src/compiler", "src/compiler/nir", "src/freedreno",
                        "src/freedreno/common", "src/freedreno/ir3"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_src, sub)]
            for sub in ("src", "src/compiler", "src/compiler/nir", "src/freedreno/ir3", "src/freedreno/isa"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_build, sub)]

            def compile_air(name: str) -> str:
                obj = td_path / ("air_" + Path(name).stem + ".o")
                run(mesa_flags + ["-c", str(air_dir / "src" / name), "-o", str(obj)])
                return str(obj)

            with concurrent.futures.ThreadPoolExecutor() as pool:
                objs += list(pool.map(compile_air, AIR_SOURCES))
            mesa_libs = [os.path.join(args.mesa_build, lib) for lib in MESA_LIBS] + ["-lz"]
            for zdir in ("/opt/homebrew/lib", "/usr/local/lib"):
                if os.path.isfile(os.path.join(zdir, "libzstd.dylib")) or os.path.isfile(os.path.join(zdir, "libzstd.a")):
                    mesa_libs += [f"-L{zdir}", "-lzstd"]
                    break

        bin_path = td_path / "nmv2_objc_runtime_test"
        run(
            [
                "xcrun",
                "clang++",
                "-isysroot",
                sdk,
                # NativeAdrenoMetalDevice subclasses IOGPU.framework's private IOGPUMetalDevice.
                f"-F{sdk}/System/Library/PrivateFrameworks",
                *objs,
                str(ffi_a),
                *mesa_libs,
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-framework",
                "IOSurface",
                "-framework",
                "IOKit",
                "-framework",
                "OSLog",
                "-Wl,-weak_framework,IOGPU",
                "-o",
                str(bin_path),
            ]
        )
        run([str(bin_path)])
        air_mode = "AIR/Mesa ENABLED" if with_air else "AIR/Mesa SKIPPED (-DNM_V2_NO_AIR_COMPILER=1)"
        selected = os.environ.get("NMV2_OBJC_TEST_FILTER") or "all"
        print(f"SUMMARY: nmv2_objc_runtime_test PASS [mock_device={mock_dev}, features={features}, "
              f"filter={selected}, {air_mode}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
