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

The plug-in keeps the daemon session open during startup or a power pause. Calls run on Metal with `EAGAIN` until the DSP is ready. The plug-in checks readiness at most once per 100 ms, on demand. A busy client, a pre-submission deadline or a recycling DSP process also returns `EAGAIN` without retiring the graph. Only `EIO`, `ENOTSUP` and a confirmed DSP timeout (`ETIMEDOUT`) permanently reject a graph on a runtime error. A timeout also discards the session. A lost IPC connection disables attempts for 30 seconds.

The first successful run compares every output to Metal, with exact integer comparison and cosine ≥ 0.9995 and relative L2 ≤ 0.01 per floating output. Three more successful runs measure warm medians. Only a candidate at most 90% of the GPU time can serve the next call. The first call after every thousand checks again. Measured times include conversion, IPC, synchronization and publishing the result. Failed comparisons retire that specialization.

A terminal operation can write straight into its private DSP output span when the physical FP16 dimensions and length match, exactly one operation writes it, and only one target reads it. Shared results and shape-changing aliases retain a copy. This optimization never gives the DSP the application's destination buffer.

Every candidate call checks each input while packing. Non-finite float inputs and FP32 magnitudes above 65,504 fall back before submission. All outputs are checked in private staging buffers before the first write to a supplied destination. Non-finite half results fall back to Metal. If any input exceeds twice its largest verified magnitude, both paths run again and Metal supplies that call's result. Only successful comparisons raise the per-input maxima. The statistics line counts range refusals, non-finite inputs, non-finite outputs and additional comparisons separately.

The FP32↔FP16 layout conversion uses interleaved NEON loads and stores for two, three and four channels, and two groups of four for eight-class segmentation. Other planar layouts use 32×32 bands. Starting at 786,432 elements (512×512 RGB), large conversions split into disjoint pixel ranges across at most four workers, capped at the performance-core count. Each worker checks its own range; the caller combines all peaks before submission or publication.

## Reproduce on a Mac

From this checkout, with the matching companion Pad Mini sources available:

```sh
tools/check-npu-client                   # compare against ../../OPPO-Pad-Mini-npu
nice tools/test-npu
nice tools/build-npu-check               # build/npu/npu_metal_check and -v1
nice tools/test-a829
nice tools/build-bundle-a829
```

The host suite builds the matching simulator under `build/npu/` and needs local Mach bootstrap registration and a real Apple Metal device. It starts private `--simulate` instances, including one-second STARTING and PAUSED intervals, an unresponsive daemon and deliberately failed runs, then stops them. Simulator times test the routing logic only.

The same suite builds `build/npu/convert`. Run it separately to compare output bits and peak values against the original serial band conversion. Its `CONVERT` lines report medians of 21 warm calls on preallocated buffers, excluding Metal allocation, IPC and the DSP.

For an in-process trial, put `nm_hook.dylib`, `NMAdrenoMetal.bundle` and `npu_metal_check` in one directory. Before the daemon is installed, check the fallback with the switch **on**. It requires EPIPE and compares every result with a separate Metal run or the exact identity-matrix result.

```sh
export NM_HOOK_BUNDLE="$PWD/NMAdrenoMetal.bundle"
NM_NPU_OFFLOAD=1 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check no-daemon
```

After the daemon and DSP checks on the tablet, use a matching module (ABI 0x0001001b):

```sh
export NM_HOOK_BUNDLE="$PWD/NMAdrenoMetal.bundle"
NM_NPU_OFFLOAD=0 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check
NM_NPU_OFFLOAD=1 NM_NPU_STATS=1 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check
NM_NPU_OFFLOAD=1 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check bench sr256
```

Use the ABI 1 alternate only if the tablet cannot start the ABI 0 executable. With offload enabled, the checker waits up to five seconds for the plug-in's session before the first case and prints `READY wait_ms=…`. A startup failure stops the run with a single diagnostic. GPU-only and `no-daemon` skip this wait.

Each case reports PASS or FAIL. `used=1` means a result was actually served by the NPU; a slower candidate can pass verification and remain on the GPU. Always report **Metal + NPU** alongside **GPU-only**. Do not compare a simulator time with a tablet time.

The checker retries each deferred call for up to five seconds. `eagain` counts deferrals across the case. The GPU fallback is checked but does not consume a sample or enter the timing medians. A graph case needs seven samples: one initial comparison, three warm comparisons and three calls on the selected path. Matrix cases take six samples, then separately exercise a dirty command buffer and a completion handler.

### Named benchmarks

Run `bench` without a name for all ten, or append one of these names. The inputs and weights are deterministic synthetic data, not trained models.

- `sr256`, `sr512`: 2× RGB super-resolution, 11 or 8 convolution layers respectively, depthwise spatial filtering and pixel shuffle. The smaller image uses 32/64-channel blocks; the larger stays at 32 channels.
- `mobile192`, `mobile224`: MobileNet-style backbone with 13 depthwise/pointwise blocks and global average pooling.
- `seg256`, `seg512`: eight-class encoder/decoder with a skip connection and full-resolution softmax.
- `face192`: 68 pairs of landmark coordinates from a 192×192 RGB input.
- `gemm512`, `gemm1024`, `gemm2048`: square FP32 products with two live inputs.

The time columns are in microseconds. After a cold comparison, GPU-only and Metal + NPU are the respective medians of three warm runs. Input conversion, submission, DSP execution, wake and output conversion are separate medians; they exclude some IPC and waiting overhead and need not sum to the total. Submit and wake are hardware counters, zero in simulation. `returned` measures subsequent calls on the selected path. Weights, external scratch, total shared arena (including inputs and outputs), and on-chip VTCM are in bytes.

For DSP replay on the Mac, create an empty directory after `tools/build-npu-test`, then run `NM_NPU_OFFLOAD=1 build/npu/check plans DIRECTORY`. The default is `build/npu/metal-plans`. Existing plan files are never overwritten. Each `.plan` contains the unmodified wire descriptors. The matching `.spans` lists use, byte offset and byte length in decimal, in client order. Neither file contains tensor data.
