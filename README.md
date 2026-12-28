# NativeMetal-A829

为 **OPPO Pad Mini**（OPD2515，骁龙 8 Gen 5 / SM8845P）开发的实验性 macOS 27 显卡驱动。它将 Metal 着色器编译为 Adreno 829 指令，直接提交绘图和计算命令，不需要 metal2vulkan 或 Turnip。

[English: build, results and limitations](A829.md) · [编译和试用](#编译和试用) · [已知限制](#已知限制)

## 真机验证

2026-12-28，在 leap11 上修复了 [Core Image 运行时编译](A829.md#core-image-runtime-compilation-26c5035r)。OPD2515 的反色测试从无输出变为 16,384 个像素全部正确。搭配[平板端集成分支](https://github.com/Weverses/OPPO-Pad-Mini-macOS-Release/tree/feat/ane-live-text)的内核配置，「预览」和「照片」均能显示大图并复制实况文本。系统识字依赖平板端的临时 ANE 服务，与默认关闭的 [MPS 计算卸载](objc/NativeAdrenoMetalV2/npu/README.md)分开测试。

2026-12-25，在一台已安装 macOS 27.3（26C5035r）的 OPD2515 上，用 Pad Mini 内核 `a801d574` 和 [NativeMetal `ec0c8b7`](https://github.com/Weverses/NativeMetal-A829/commit/ec0c8b730cad2b79f5f29fc88271d4528b8e250b) 从内存启动。系统默认使用 `NMAdrenoMetal`，未启用额外提频。

| 检查 | 结果 |
|---|---|
| 系统默认 Metal 设备 | **34/34 通过**，覆盖计算、参数缓冲、SIMD 矩阵、IOSurface、分块渲染、深度和模板等 |
| 微信输入法 3.0.4 | 拼音输入“你好”“中国”均成功上屏。启动后观察约 4 分钟，进程未重启，未见新增崩溃报告 |
| 带线程组屏障的深分支着色器 | 该测试管线报告每组上限 896 个线程，实际运行的 128 个线程输出全部正确 |
| 桌面与 GPU | WindowServer、Dock、Finder 进程未重启；测试结束时 GPU 任务提交与完成计数相同，未记录 SMMU 错误 |

此前，IR3 编译器遇到需要同步、但超出 GPU 并发容量的线程组时，会直接终止应用，微信输入法启动时触发过这条路径。`ec0c8b7` 改为拒绝无法执行的固定尺寸，并在派发时检查动态尺寸。[查看编译器补丁](patches/0006-ir3-barrier-residency.patch)

## 编译和试用

在装有 Xcode 和 macOS 27 SDK 的 Mac 上准备好[构建依赖](A829.md#build)，从干净的检出目录运行：

```bash
rustup toolchain install 1.98.0 -c rust-src
tools/build-bundle-a829    # 在 build/ 下生成 NMAdrenoMetal.bundle，打印路径和 CDHash
tools/test-a829            # 可选：运行 Mac 主机测试，不需要平板
```

**构建前请核对来源。** 这是 Weverses 维护的实验分支。[构建脚本](tools/build-bundle-a829) 以当前用户权限运行，会获取 Mesa 和 UniXNU 的 Python 脚本。固定版本和校验值见[构建依赖与信任边界](A829.md#build-inputs-and-trust)。

**试用前请保留可启动的 Turnip 镜像。** 如果平板已能运行 macOS，可[手动制作 RAM 镜像](A829.md#try-it-on-a-tablet)。[Pad Mini PR #137](https://github.com/GuangYiDing/OPPO-Pad-Mini-macOS-Release/pull/137) 提供可选打包入口；使用时先核对该分支 `scripts/nativemetal.py` 的 `REVISION`。打包器会另行下载指定版本，不使用本地源码。

> 例如，[PR 提交 `d7d4c20`](https://github.com/Weverses/OPPO-Pad-Mini-macOS-Release/blob/d7d4c20b02260d2642e416091919685fa6b36b90/scripts/nativemetal.py#L15-L16) 固定的是 `9f21973`，不包含上述微信输入法修复。

在平板终端运行 `ioreg -rc IOAccelerator -l | grep MetalPluginName`，确认显示 `NMAdrenoMetal`。要回退，请重启并选择已验证的 Turnip 镜像，确认显示 `NativeAdrenoMetal`。

## 已知限制

- 2× / 4× MSAA 默认按单采样绘制。参数缓冲对应用报告为 Tier 1。
- 不支持 OpenCL、PVRTC、`MTLBinaryArchive` 和动态航拍壁纸的视频格式。
- 尚未验证游戏、外接屏、睡眠唤醒、长时间使用或其他 Adreno 829 设备。
- 内核无法自动恢复卡死的 GPU。试用前请保存工作，画面冻结时可能需要长按电源键重启。

## 性能记录

以下数据来自同一台平板上较早的 Pad Mini v0.5.2 测试。全屏动画在 144 Hz 屏幕上运行，NativeMetal 两次均启用了额外的 GPU 提频策略。

| 项目 | metal2vulkan + Turnip | NativeMetal 12 月 24 日 | NativeMetal 12 月 25 日合入上游改动后 |
|---|---:|---:|---:|
| Geekbench 7.1.2 Metal | 12 | 9952 | 13431 |
| 跑完的子测试 | 3/11 | 11/11 | 11/11 |
| 全屏动画（帧/秒） | 124 | 142 | 143 |

Turnip 有 8 项因着色器编译错误未完成，不能用总分比值推算加速倍数。NativeMetal 未提频时该动画为 55–58 帧/秒；持续动画下，提频会额外消耗约 2.9 W。[测试条件和提频方法](A829.md#frame-rate)

同一阶段还试过系统设置、调度中心、Safari、地图、国际象棋和 H.264 / HEVC 视频，画面正常。

## 来源与许可

基于 [deanu/NativeMetal-A830](https://github.com/deanu/NativeMetal-A830) 的 `9cf9cce8`，源自 [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal)。后续合入 [22p-Alex/NativeMetal-A830](https://github.com/22p-Alex/NativeMetal-A830) 的 16 个提交，以及 UniXNU 的着色器编译器（`349bfcf`）和 PR #87、#88、#108。

上游采用 [BSD-2-Clause-Patent](LICENSE)，A829 新增代码采用 MIT。各文件许可和例外见[来源说明](A829.md#source-and-licence)。Adreno 830 的说明见 [A830.md](A830.md)。

<details>
<summary>原项目文档：Adreno 740 / Xiaomi Pad 6S Pro（不是 A829 的构建指南）</summary>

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

</details>
