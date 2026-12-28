# MPS on the OPD2515

To try a program for one run, start it with `NM_NPU_OFFLOAD=1 NM_NPU_STATS=1` after installing the OPD2515 daemon and selecting the A829 plug-in. The plug-in is off by default. An administrator can also put an array of executable names under `EnabledProcesses` in `/Library/Preferences/org.opd2515.npu.plist`. The setting `NM_NPU_OFFLOAD=0` takes precedence. System UI processes are excluded.

Enabling offload alone preserves FP32 on the GPU. It permits real-valued FP16 graphs and matrix products. To let a program run FP32 work at half precision, **also** set `NM_NPU_FP32=1` or list its executable under `ReducedPrecisionProcesses` in the same plist. `NM_NPU_FP32=0` overrides the reduced-precision list. The SDK's Winograd intermediate flag does not allow narrowing an entire graph. Even with consent, a narrowed value cannot feed argmax, comparisons, selection or an integer result. The corresponding refusal reasons are `fp32-needs-consent` and `fp32-discrete`.

Give this second consent to neural networks, not to general numerical work. FP32 values that lie closer together than FP16 can represent become equal, so a result that is the small difference of large terms can be lost completely, for example 1.0001 − 1 in a matrix product. The comparisons below look at selected calls and cannot rule this out for the calls in between.

## Observe before enabling

From the driver checkout, run `tools/test-npu-recorder` to build and test the independent arm64/arm64e library. On the tablet:

```sh
NM_NPU_RECORD="$PWD/graphs.jsonl" DYLD_INSERT_LIBRARIES="$PWD/nm_npu_record.dylib" ./program
```

One JSON line describes an outer call. Group by pid and graph; `call` counts calls on that object. `start_ns` and `call_ns` are monotonic nanoseconds and time to return, **not** GPU completion time for an asynchronous or encoded call. Operators link to input IDs; data types are MPSDataType values. Constants are summarized, not dumped. A precompiled executable with no exposed tensors has only input and result metadata. The recorder uses the SDK's public builder signatures; operators built outside these interfaces may expose only the operation class and input links.

A program with a hardened runtime does not accept an injected library. With the plug-in as the system driver, `NM_NPU_STATS=1` prints one `NM_NPU_CALL` line for each graph it sees instead: the interface and whether its descriptor only waits, and for such calls whether other command buffers were outstanding (`idle=0`), the shape, MPSDataType and storage mode of every feed and supplied result, and under `missing` the operations no builder hook understood.

`NM_NPU_EXPORT=DIRECTORY` additionally saves each compiled graph once: the plan, the converted weights, the inputs of that call and Metal's answer, in the format `opd-npu bench DSP_DIRECTORY plans NAME` replays. These files contain the program's data. Existing files are kept, and the `.spans` file appears only when all others are complete.

## Routing

The synchronous graph path requires an explicit queue on the selected device, tracked dense shared buffers and no target operations. `runAsyncWithMTLCommandQueue` on a graph counts as synchronous when its descriptor waits until completion and is otherwise in the state of a new one: it then returns the finished results, like `run`. The plug-in compares every instance variable of the execution and compilation descriptors, private ones included, and allows only the public optimization level to differ. A handler, an event, callables or any other setting keeps the call on Metal. A program that changes a descriptor on another thread during the call has a race with Metal as well. A synchronous executable needs the original feed and target mapping from an observed compilation. Unsupported builders, mutable variables, unknown layouts, private data, and asynchronous or encoded graphs stay on Metal. So does every call made while an earlier command buffer on any observed queue is outstanding or has failed. Waiting for it would let work committed in the meantime overtake the graph. Each graph keeps at most eight specializations; a further shape runs on Metal.

For a single matrix multiply in a plain command buffer, inputs are sampled on submission, never at encode. NativeMetal handles explicit commits and implicit submissions from either wait at the same queue boundary. Prior work, an encoder, event, presentation or handler forces Metal encoding. Only untransposed rank-two FP16 or FP32 operands with alpha 1 and beta 0 qualify. Matrix offsets are honored; NDArray copies use the array's own layout-aware accessors.

The plug-in keeps the daemon session open during startup or a power pause. Calls run on Metal with `EAGAIN` until the DSP is ready. The plug-in checks readiness at most once per 100 ms, on demand. A busy client, a pre-submission deadline or a recycling DSP process also returns `EAGAIN` without retiring the graph. Only `EIO`, `ENOTSUP` and a confirmed DSP timeout (`ETIMEDOUT`) permanently reject a graph on a runtime error. A timeout also discards the session. A lost IPC connection disables attempts for 30 seconds.

The first successful run compares every output to Metal, with exact integer comparison and cosine ≥ 0.9995 and relative L2 ≤ 0.01 per floating output. Three more successful runs measure warm medians. Only a candidate at most 90% of the GPU time can serve subsequent calls. Calls 5, 8, 16, 32, 64, 128, 256 and 512 compare again, then 1,001, 2,001 and so on. A missed comparison remains due until it succeeds. A new daemon session requires a fresh comparison and warm timings. Measured times include conversion, IPC, synchronization and publishing the result. Failed comparisons retire that specialization.

Only a scalar or a value varying on the logical last axis can use the scalar or channel broadcast shortcuts. The compiler checks shapes after reshapes, including for convolution bias fusion. It converts multi-image planar results to NHWC on the DSP, preserving batch boundaries. Nearest-neighbor resizing stays on the GPU when the DSP and Metal coordinate conventions can differ.

A terminal operation can write straight into its private DSP output span when the physical FP16 dimensions and length match, exactly one operation writes it, and only one target reads it. Shared results and shape-changing aliases retain a copy. This optimization never gives the DSP the application's destination buffer.

Every candidate call checks each input while packing. Non-finite float inputs and FP32 magnitudes above 65,504 fall back before submission. All outputs are checked in private staging buffers before the first write to a supplied destination. Non-finite half results fall back to Metal. Each input tracks its largest and smallest positive verified peaks. A peak above twice its maximum, below one eighth of its minimum, or a transition to or from all zero triggers another comparison. Metal supplies that call's result. Only successful comparisons update those bounds. The statistics line counts range refusals, non-finite inputs, non-finite outputs and additional comparisons separately.

For caller-supplied outputs and matrix products the plug-in keeps private staging buffers, up to 16 MiB per specialization and 32 MiB in total. Rejection or a new session releases that storage. When the program requests a returned tensor, the plug-in leaves its lifetime to Metal: even an NDArray retained separately by the program must remain valid.

The FP32↔FP16 layout conversion uses interleaved NEON loads and stores for two, three and four channels, and two groups of four for eight-class segmentation. Other planar layouts use 32×32 bands. Starting at 786,432 elements (512×512 RGB), large conversions split into disjoint pixel ranges across at most four workers, capped at the performance-core count. On the 4 KiB-page tablet, contiguous transfers use sequential NEON. Each worker checks its own range; the caller combines all peaks before submission or publication.

## Reproduce on a Mac

From this checkout, point `OPD2515_ROOT` at the absolute path of the matching
[Pad Mini source tree](https://github.com/Weverses/OPPO-Pad-Mini-macOS-Release/tree/feat/ane-live-text).
Without it both checks use the original `../../OPPO-Pad-Mini-npu` checkout.

```sh
export OPD2515_ROOT=/absolute/path/to/OPPO-Pad-Mini-macOS-Release
tools/check-npu-client
nice tools/test-npu
nice tools/build-npu-check               # build/npu/npu_metal_check and -v1
nice tools/test-a829
nice tools/build-bundle-a829
```

The host suite builds the matching simulator under `build/npu/` and needs local Mach bootstrap registration and a real Apple Metal device. It starts private `--simulate` instances, including one-second STARTING and PAUSED intervals, an unresponsive daemon and deliberately failed runs, then stops them. Simulator times test the routing logic only.

The same suite builds `build/npu/convert`. Run it separately to compare output bits and peak values against the original serial band conversion. Its `CONVERT` lines report medians of 21 warm calls on preallocated buffers, excluding Metal allocation, IPC and the DSP.

For an in-process trial, put `nm_hook.dylib`, `NMAdrenoMetal.bundle` and `npu_metal_check` in one directory. Before the daemon is installed, check the fallback with the switch **on**. It requires EPIPE for eligible calls and checks every result against a separate Metal run. Policy refusals are reported separately.

```sh
export NM_HOOK_BUNDLE="$PWD/NMAdrenoMetal.bundle"
NM_NPU_OFFLOAD=1 NM_NPU_FP32=1 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check no-daemon
```

After the daemon and DSP checks on the tablet, use a matching module (ABI 0x0001001d):

```sh
export NM_HOOK_BUNDLE="$PWD/NMAdrenoMetal.bundle"
check() { NM_NPU_OFFLOAD=1 DYLD_INSERT_LIBRARIES="$PWD/nm_hook.dylib" ./npu_metal_check "$@"; }
NM_NPU_FP32=0 check precision
NM_NPU_FP32=1 check precision
NM_NPU_FP32=1 check review
NM_NPU_FP32=1 check implicit
NM_NPU_FP32=1 check
NM_NPU_FP32=1 check bench
NM_NPU_FP32=1 check variants
```

Use the ABI 1 alternate only if the tablet cannot start the ABI 0 executable. With offload enabled, the checker waits up to five seconds for the plug-in's session before the first case and prints `READY wait_ms=…`. A startup failure stops the run with a single diagnostic. GPU-only and `no-daemon` skip this wait.

Each case reports PASS or FAIL. `used=1` means a result was actually served by the NPU; a slower candidate can pass verification and remain on the GPU. Always report **Metal + NPU** alongside **GPU-only**. Do not compare a simulator time with a tablet time.

Each standard case takes 12 fresh inputs: normal, positive uniform, sparse, tiny, one large outlier and constant, then a second draw of each. Matrix cases also exercise a dirty command buffer and a completion handler. The checker retries each deferred sample for up to five seconds. `eagain` counts deferrals. A deferred call is checked but does not consume a sample or enter the timing medians.

A separate GPU invocation uses the same input outside the timed interval, including after qualification. `npu_checked` counts answers actually served by the NPU and checked against that invocation; `worst_l2` and `min_cosine` cover those answers. Integer outputs must match exactly. PASS means the application received correct results and routing was consistent. A rejected candidate can therefore pass with `used=0`. Inspect `reason`: `reference-only` and `mismatch` mean the internal comparison rejected the candidate; the GPU result stood.

`review` runs the original masked-then-changing counterexamples. To isolate one, append `fp32-argmax`, `matrix-cancellation`, `spatial-broadcast`, `spatial-bias-reshape` or `batch-pool`. On the tablet, `implicit` exercises both waits without commit, followed immediately by a same-queue graph. `waiting` checks that a descriptor that only waits is served by the NPU, that a graph sees the results of earlier work on its queue and not those of later work, and that every other form of descriptor stays on Metal and keeps its handlers and events. `variants` runs the small suite and all ten workloads with batches of two and three and odd sizes. Append `small` or one benchmark name to narrow the run. Batch-one-only operations, including convolution, exercise GPU fallback there.

### Named benchmarks

Run `bench` without a name for all ten, or append one of these names. The inputs and weights are deterministic synthetic data, not trained models. Each workload runs as two independent programs with identical data. `buffers=reuse` rewrites preallocated inputs and supplies an output buffer. `buffers=fresh` creates new inputs each time and asks for a new result. Both use a separate, persistent GPU reference destination so validation does not consume an extra transient buffer from the driver's pool.

- `sr256`, `sr512`: 2× RGB super-resolution, 11 or 8 convolution layers respectively, depthwise spatial filtering and pixel shuffle. The smaller image uses 32/64-channel blocks; the larger stays at 32 channels.
- `mobile192`, `mobile224`: MobileNet-style backbone with 13 depthwise/pointwise blocks and global average pooling.
- `seg256`, `seg512`: eight-class encoder/decoder with a skip connection and full-resolution softmax.
- `face192`: 68 pairs of landmark coordinates from a 192×192 RGB input.
- `gemm512`, `gemm1024`, `gemm2048`: square FP32 products with two live inputs.

Times are in microseconds. GPU-only and Metal + NPU are medians of three warm trials after the cold comparison. For each trial the checker adds the same caller allocation time (`input_alloc`) to both paths before taking medians. Random input generation and the independent GPU check are outside both timings. The plug-in bases routing on `gpu_run` and `npu_run`, which start after the caller prepares its inputs. `returned` measures later calls on the selected path, including caller allocation and excluding rechecks.

Input conversion, submission, DSP execution, wake and output conversion are separate medians; they exclude some IPC and waiting overhead and need not sum to the total. Submit and wake are hardware counters, zero in simulation. Within `convert_back`, `output_alloc` measures Metal buffer creation and `unpack` measures conversion and finite checks. `private_hits` and `allocations` count reuse and new Metal buffer requests over the three warm trials. A new request may still hit the driver's own pool. Weights, external scratch, total shared arena (including inputs and outputs), and on-chip VTCM are in bytes.

For DSP replay on the Mac, create an empty directory after `tools/build-npu-test`, then run `NM_NPU_OFFLOAD=1 NM_NPU_FP32=1 build/npu/check plans DIRECTORY`. The default is `build/npu/metal-plans`. Existing plan files are never overwritten. Each `.plan` contains the unmodified wire descriptors. The matching `.spans` lists use, byte offset and byte length in decimal, in client order. Neither file contains tensor data.
