# NativeMetal-A829

macOS 27 在 **Adreno 829**（骁龙 8 Gen 5 / SM8845P，OPPO Pad Mini / OPD2515）上的原生 Metal 驱动。应用的 Metal 着色器和绘图命令直接编译成显卡指令，
不经过 metal2vulkan 和 Turnip。实验性质，用之前请先看下面的“还不行的地方”。

*A native Metal driver for the **Adreno 829** (Snapdragon 8 Gen 5 / SM8845P, OPPO Pad Mini) on macOS 27, without metal2vulkan or
Turnip. Experimental. How it differs, how to build and how to try it, in English: [A829.md](A829.md).*

## 实测

同一台平板，macOS 27.3（26C5035r），[OPPO-Pad-Mini-macOS-Release](https://github.com/GuangYiDing/OPPO-Pad-Mini-macOS-Release) v0.5.2，2026-12-25：

| | 自带驱动（metal2vulkan + Turnip） | NativeMetal-A829 |
|---|---|---|
| Geekbench 7.1.2 Metal | 12（11 项里 8 项报着色器编译错误） | **13431**（11 项全部跑完） |
| 全屏动画 | 124 帧 | 143 帧 |

- 整个系统都在用它：桌面、系统设置、调度中心、Safari、地图、国际象棋、H.264 / HEVC 视频，画面正常，内核没有报错。
- 2026-12-25 合入了上游的改动（见“来源”），12 月 24 日的第一版是 9952 分、142 帧。应用放在参数缓冲（argument buffer）里的纹理和缓冲，从这一版起才能用。
- 新驱动的帧率要配合内核的启动参数 `ui-swap-boost=1`，见 [A829.md](A829.md#frame-rate)。不加的话显卡频率上不去，动画只有 55–58 帧。

## 还不行的地方

- 抗锯齿（2x / 4x MSAA）默认只按一个采样画。
- 没有 OpenCL、PVRTC 纹理和 MTLBinaryArchive；动态航拍壁纸的视频格式不支持。
- 没测过：游戏、外接屏、睡眠唤醒、长时间使用，以及其他 Adreno 829 设备。
- 平板的内核不会重启卡死的显卡。万一卡死，画面会冻结，要长按电源键重启。

## 编译和试用

```bash
tools/build-bundle-a829    # 生成 NMAdrenoMetal.bundle
tools/test-a829            # 在 Mac 上跑全部测试，不需要平板
```

需要装什么、怎么放进平板的启动镜像，见 [A829.md](A829.md)。建议先用 `fastboot boot` 从内存启动，重启就回到原来的系统。

## 来源

基于 [deanu/NativeMetal-A830](https://github.com/deanu/NativeMetal-A830) `9cf9cce8`，它又来自
[UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal)。2026-12-25 又合入了 [22p-Alex/NativeMetal-A830](https://github.com/22p-Alex/NativeMetal-A830)
的 16 个提交，以及 UniXNU/NativeMetal `349bfcf` 的着色器编译器和它的 PR 87、88、108。完整的提交历史和作者都保留着，出处和许可证见 [A829.md](A829.md#source-and-licence)。
下面是原项目的说明，写的是 Adreno 740；Adreno 830 的说明在 [A830.md](A830.md)。

---

# NativeMetal

Standalone native **Metal → Adreno 740** GPU driver for Xiaomi Pad 6S Pro (`sheng`, Qualcomm SM8550, Adreno 740 `chip_id = 0x43050a01`, `3048×2032 @ 120 Hz`) running macOS on UniXNU — with **zero** `metal2vulkan`, Vulkan/Turnip runtime, or `libLLVM` dependency.

## Architecture

```
macOS Metal API (WindowServer / QuartzCore / RenderBox / CoreImage / MPS / Apps)
        │
        ▼
objc/NativeAdrenoMetalV2/        arm64e Objective-C++ Metal frontend bundle (+ PAC trampoline)
        │
        ├──► cpp/air-to-nir/     Direct Apple AIR 2.9 → Mesa NIR → Adreno 740 IR3 compiler + atomic Format-v3 disk cache
        │
        ▼
rust/native-metal-v2-ffi/        Checked C ABI bridge (offset-based batch serialization, zero raw pointers)
        │
        ▼
rust/metal-plan/                 Platform-agnostic render-pass / GMEM / UBWC4 / hazard / residency / fence planner
        │
        ├──► cpp/pm4-a740/       Adreno 740 PM4 command-stream emitter (pinned upstream Mesa XML register headers)
        │
        ├──► rust/backend-xnu-adreno/   macOS/XNU NativeAdrenoABI v2 (`AGXAccelerator`) + `GopFramebuffer` scanout backend
        └──► rust/backend-linux-msm/    Linux `/dev/dri/renderD128` (`drm/msm`) hardware test backend
```

## Repository Layout

- `schema/`: Cross-language binary contracts (`command_batch.schema`, `resource_contract.schema`, `fence_contract.schema`, `rpc_protocol.schema`) and verified C/C++ + Rust ABI headers.
- `manifests/`: Reproducible hardware, register, and Mesa pin manifests (`mesa_pin.json`, `xnu_mesa_audit.json`, `rd_170_manifest.json`).
- `rust/metal-plan/`: Platform-agnostic Metal execution planner, `O(1)` hazard tracker, aliasing domains, GMEM tile planner, and fence/retirement state machine.
- `rust/native-metal-v2-ffi/`: FFI glue between the macOS Metal bundle, `metal-plan`, `pm4-a740`, and `backend-xnu-adreno`.
- `rust/backend-xnu-adreno/`: XNU `NativeAdrenoABI v2` kernel transport and `GopFramebuffer` presentation backend.
- `rust/backend-linux-msm/`: Linux `drm/msm` ioctl backend plus `devfreq`/OPP/thermal/performance-counter readers for direct silicon verification.
- `rust/runner-tablet/`: Static `musl` BusyBox executor (`pm4-runner`) for live Adreno 740 hardware tests.
- `rust/harness-host/`: Host-side hardware regression and microbenchmark harness (`smoke-3d`, `smoke-frame2`, GMEM/FP16 probes).
- `cpp/pm4-a740/`: Adreno 740 PM4 emitter (Sysmem, GMEM, UBWC4, MSAA 4×, multi-MRT, indirect draws, primitive restart, per-tile state management) using pinned upstream Mesa headers (`85fda3b36405`).
- `cpp/air-to-nir/`: Direct Apple AIR bitcode → Mesa NIR → Adreno 740 IR3 compiler (`air-to-nir-v9`), stitching graph lowering, and atomic POSIX disk cache.
- `cpp/compiler-shim/`: Thin C ABI shader compilation shim.
- `objc/NativeAdrenoMetalV2/`: macOS `arm64e` Metal bundle (`MTLDevice`, queues, command buffers, render/compute/blit encoders, `IOSurface` import + 32B-pitch GPU shadow backing, `RustPacBoundary.c`).
- `linux-busybox/`: Minimal BusyBox initramfs and scripts for RAM-only live Linux `drm/msm` silicon testing.
- `tools/`: Offline ABI/schema checkers, C++ ASan/UBSan + Mesa `cffdump` runners, and Rust↔C++ end-to-end verification scripts.

## Offline Verification

```bash
python3 tools/verify_schemas.py
python3 tools/run_cpp_tests.py
RUSTFLAGS="-D warnings" cargo test --workspace
python3 tools/verify_rust_cpp_e2e.py
python3 cpp/air-to-nir/tools/run_air_tests.py
python3 tools/run_objc_tests.py   # macOS only: ObjC++ runtime against the host-mock FFI
```

## Design Principles

1. **Zero translation runtime**: No `metal2vulkan`, Vulkan ICD/Turnip runtime, or `libLLVM` in any runtime crate, library, or macOS bundle.
2. **Checked cross-language boundaries**: No raw pointers across Rust ↔ C++ or Host ↔ Tablet boundaries; all batch/resource/fence tables use checked relative offsets and generation-tagged GPU addresses.
3. **Hardware-first verification**: Register layouts are pinned directly to upstream Mesa Adreno XML and validated via Mesa `cffdump`, live Linux `drm/msm` silicon regressions, and macOS desktop runs on `sheng`.

## License

BSD-2-Clause-Patent. See [LICENSE](LICENSE). Third-party files under `cpp/pm4-a740/third_party/mesa-registers/` remain under their upstream MIT license.
