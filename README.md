# NativeMetal

Mainline native **Metal -> Adreno 740/750** GPU driver for UniXNU on macOS 27 and iOS/iPadOS 27, with zero `metal2vulkan`, Vulkan/Turnip, or `libLLVM` dependency.

- **Pipeline**: `objc/NativeAdrenoMetalV2` -> `cpp/air-to-nir` (direct AIR 2.9 -> NIR -> IR3 + atomic v3 disk cache) -> `rust/metal-plan` -> `cpp/pm4-a740` -> `rust/backend-xnu-adreno` -> `UniXNU/Adreno740`.
- **Capabilities**: Hybrid 16 KiB/4 KiB CPU + 4 KiB GPU IOVA (2 MiB / 64 KiB aligned), Method 21 `SubmitManifestFlex`, UBWC 4.0 direct/companion DPU scanout, 120 Hz async WindowServer/backboardd pacing, and `tools/rust_arm64e_pac.cpp` for arm64e builds.
- **Adreno 829/830/840 (A8XX)**: the same pipeline with its own command emitter, texture descriptors and UBWC layouts in `cpp/pm4-a8xx`; every place that differs asks for the chip.

Build and interface details: [documentation](https://unixnu.com/drivers/native-metal). Component sources and dependencies: [catalog](https://unixnu.com/reference/components).

## Adreno 829 development (branch `integration`)

Start new OPD2515 changes here. This GPU-only line builds on `opd2515` at `5b5e2af`.
[Validation and integration decisions](tools/validation/README.md) cover the host, Apple reference GPU,
isolated tablet bundle, performance comparisons, and offline 3DMark / Geekbench results.

## Build for the Adreno 829

On a Mac with Apple silicon, the Command Line Tools and a macOS 27 SDK; nothing else has to be installed, and nothing is:

```sh
tools/build-bundle build/out              # build/out/NMAdrenoMetal.bundle, and build/out/build.txt says what it was made from
tools/compare-bundles build/out/NMAdrenoMetal.bundle <another one>
```

The [Mesa memory probes](tools/mesa-memory/) use the same build to check peak memory and correctness of NIR copy propagation and IR3 liveness.

On Adreno 829, use direct compute encoders for pipelines that bind textures. Compute indirect command buffers (ICBs)
are opt-in: the replay path binds buffers by index and cannot restore a missing texture binding. To test a buffer-only
ICB client, launch it with `NATIVE_METAL_ENABLE_ICB=1`. Draw ICBs and dispatches with indirect grid dimensions are
unchanged. `NATIVE_METAL_ENABLE_ICB=0` still disables both draw and compute ICBs.

Every input is pinned: Mesa by commit and tree (`manifests/mesa_pin_a8xx.json`), the tools and Rust by SHA-256 (`manifests/bundle_downloads.txt`).
`tools/build-bundle --help` lists the steps. The bundle is signed ad hoc; the system that loads it has to trust its CDHash. The
[OPPO Pad Mini port](https://github.com/GuangYiDing/OPPO-Pad-Mini-macOS-Release) pins its release separately. Origins and licences: [NOTICE](NOTICE).
