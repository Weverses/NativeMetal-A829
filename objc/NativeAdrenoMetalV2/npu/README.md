# MPS on the OPD2515

To try a program for one run, start it with `NM_NPU_OFFLOAD=1 NM_NPU_STATS=1` after installing the OPD2515 daemon and selecting the A829 plug-in. The plug-in is off by default. An administrator can also put an array of executable names under `EnabledProcesses` in `/Library/Preferences/org.opd2515.npu.plist`. The setting `NM_NPU_OFFLOAD=0` takes precedence. System UI processes are excluded.

## Observe before enabling

From the driver checkout, run `tools/test-npu-recorder` to build and test the independent arm64/arm64e library. On the tablet:

```sh
NM_NPU_RECORD="$PWD/graphs.jsonl" DYLD_INSERT_LIBRARIES="$PWD/nm_npu_record.dylib" ./program
```

One JSON line describes an outer call. Group by pid and graph; `call` counts calls on that object. `start_ns` and `call_ns` are monotonic nanoseconds and time to return, **not** GPU completion time for an asynchronous or encoded call. Operators link to input IDs; data types are MPSDataType values. Constants are summarized, not dumped. A precompiled executable with no exposed tensors has only input and result metadata. The recorder uses the SDK's public builder signatures; operators built outside these interfaces may expose only the operation class and input links.

## Routing

The synchronous graph path requires an explicit queue on the selected device, tracked dense shared buffers and no execution descriptor or target operations. A synchronous executable needs the original feed and target mapping from an observed compilation. Unsupported builders, mutable variables, unknown layouts, private data, outstanding work on any observed queue, and asynchronous or encoded graphs stay on Metal. Each graph keeps at most eight specializations; a further shape runs on Metal.

For a single matrix multiply in a plain command buffer, inputs are sampled at commit, never at encode. Prior work, an encoder, event, presentation or handler forces Metal encoding. Only untransposed rank-two FP16 or FP32 operands with alpha 1 and beta 0 qualify. Matrix offsets are honored; NDArray copies use the array's own layout-aware accessors.

The first call compares every output to Metal, with exact integer comparison and cosine ≥ 0.9995 and relative L2 ≤ 0.01 per floating output. Three more calls measure warm medians. Only a candidate at most 90% of the GPU time can serve the next call. The first call after every thousand checks again. Measured times include conversion, IPC, synchronization and publishing the result. Failed comparisons or permanent errors retire that specialization. A lost daemon disables attempts for 30 seconds.

## Reproduce on a Mac

Build the simulator in the companion Pad Mini checkout first. From this checkout:

```sh
tools/check-npu-client
nice tools/test-npu                       # default companion checkout: ../../pad-mini-npu
nice tools/build-npu-check               # build/npu/npu_metal_check and -v1
nice tools/test-a829
nice tools/build-bundle-a829
```

The host suite needs local Mach bootstrap registration and a real Apple Metal device. It starts private `--simulate` instances, including deliberately failed runs, then stops them. Simulator times test the routing logic only.

For an in-process trial, put `nm_hook.dylib`, `NMAdrenoMetal.bundle` and `npu_metal_check` in one directory. After the daemon and DSP checks on the tablet:

```sh
export NM_HOOK_BUNDLE="$PWD/NMAdrenoMetal.bundle"
NM_NPU_OFFLOAD=0 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check
NM_NPU_OFFLOAD=1 NM_NPU_STATS=1 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check
```

Use the ABI 1 alternate only if the tablet cannot start the ABI 0 executable. Each case reports PASS or FAIL. `used=1` means a result was actually served by the NPU; a slower candidate can pass verification and remain on the GPU. Always report **Metal + NPU** alongside **GPU-only**. Do not compare a simulator time with a tablet time.
