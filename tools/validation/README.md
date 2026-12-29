# NativeMetal integration on OPD2515

Start a change from `integration`. Keep the workload, its expected output and the change together.
Use the same tool to check a baseline and a candidate. The branch is GPU-only; a benchmark with
Hexagon offload, a different kernel, or pass tracing belongs to a separate experiment.

## Run the gates

From a clean commit on an Apple silicon Mac with a macOS 27 SDK and Python 3.10+:

```sh
tools/build-bundle build/out
tools/validate host build/out
tools/validate reference build/out
export OPD2515_ROOT=/path/to/OPPO-Pad-Mini-main-gpu
tools/validate tablet build/out --out build/runs/baseline
# Build the next commit, run host, then run tablet with --out build/runs/candidate.
tools/validate compare build/runs/baseline build/runs/candidate
```

Each run gets a new directory (default `BUILD/runs/TARGET-TIME`) with `report.md`, machine-readable
`report.json` and raw logs. The host and tablet commands require the matching build receipt.
Use a fresh build directory for independent builds. The bundle step refreshes provenance even after
a documentation-only commit.

* **Host**: Gen8 emitter and frontend rules, AIR units, barycentric lowering, CPU evaluation of NIR,
  UBWC pool exclusion, and three Mesa memory probes. The probes check algorithm outputs and a
  32 MiB peak-growth budget. No tablet lease.
* **Reference**: Apple's system Metal device runs 10 common programs plus multiview/MSAA, tile
  imageblock and Metal 4 argument-table checks. These establish expected values, not A829 support.
* **Tablet**: OPD2515 already running macOS 26C5035r. Use the board checkout with
  `tests/desktop_resize.mm`, `scripts/device_lease.py`, `scripts/usb_console.py` and
  `scripts/daily_workload_lib.py`. The runner needs an existing SSH ControlMaster to the tablet
  (`OPD_SSH_CONTROL`, default `/tmp/nm-a829-link-UID/cm`) and USB console
  (`OPD_SERIAL_PORT`, default `/dev/cu.usbmodemOPD25151`). It builds before taking the
  exclusive UI lease, verifies the signed bundle and the actual device implementation, and runs
  in a private temporary directory. Only that directory is removed. No reboot or driver install.
  Run one validator per build directory at a time.

The tablet gate covers 67 phases: three Mesa probes, MRT in default and forced system memory,
desktop allocation and recovery, ten graphics scenarios, serial/scoped dependencies, mixed bindings,
six traversal group sizes, aliasing, views, borders, large grids, packed dispatch/MPS, Core Image,
and 3,996,096,000 coherence checks. Then 43 isolated smoke steps, three cold/three cache-only
executions in separate processes, and the seven-library compiler corpus. GPU loss, CB0 or SMMU
faults, incomplete output, wrong pixels or desktop process replacement fail the run.

**Compiler baseline**: 429/450 functions compile. The [21 known refusals](corpus-26C5035r.txt)
are eight missing linked functions in RenderBox and thirteen unsupported tile intrinsics in QuartzCore.
The allowlist binds the library, function and status. A newly refused function fails even if another
starts working. Ratchet the list down after verifying an improvement. The historical 558-function
memory study included three other libraries; do not compare its peak directly to this corpus.

## Isolate a rendering or scheduling change

Use the short A829 suite during development. It uses the same board, SSH
connection and temporary staging area as the tablet gate. Run the full gate
separately before promoting a build.

```sh
tools/validate tuning build/out --out build/runs/tuning
```

The runner checks eight adjacent 4 KiB uploads, crossing reads, subsequent
overwrites and a whole-buffer readback. It checks Tier-2 argument-buffer
constants in two processes (`NM_AIR_CONST_WINDOWS=0` and `1`), with early exits,
zero and nonzero loop trips and a dynamic byte offset. For compiler-side
negative cases and cold/warm cache separation on the host use
`python3 tools/nm-gpubench/tests/check_constant_window.py build/out`.

Each timed workload uses one ABBA sequence in separate processes. A disables
the change and B enables it on the **same signed driver**. Other timed switches
stay off. The runner forces system memory, disables shader caches and NPU
offload, checks the loaded bundle and verifies output. Compare the two run
medians per mode. A negative time delta means less time. A short pair screens
for regressions; inspect the individual samples in `report.json` before drawing
conclusions from a small difference.

| Workload | Switch (0 disables) | What must happen |
|---|---|---|
| Small and indexed depth | `NATIVE_METAL_A829_LRZ_PREFIX` | For either depth direction, LRZ covers two visible draws and 32 or 128 occluded draws. It stops before four feedback draws. |
| Six-target feedback | `NATIVE_METAL_A829_FBD_REUSE` | 7,168 standalone drains disappear. The 255 repeat reads per frame save 3,570 additional FastSync operations. Keep the first dependency, all self-feedback and explicit Metal barriers. Check 11,010,048 pixels. |
| Fetch scheduling | [`NM_AIR_FETCH_WINDOW`](../nm-gpubench/tests/fetch_window.md) | Only the long buffer kernel selects the wider window. Texture, short buffer and high-residency filters retain the original schedule. |
| Half selection | `NM_AIR_HALF_SELECT` | Select half lanes before the single FP32 widening, leaving FP32 arithmetic intact. Match all four channels in the lane, branch and shared-value controls. |

The optional monotone-depth proof shares the mandatory command-budget walk.
For mixed passes larger than 16 KiB of command headers, require a large depth
surface and at least eight direct indexed mesh draws within the proven prefix.
Long fullscreen-quad passes showed no consistent benefit. The ordinary tablet
gate checks that its non-indexed 770-draw workload stays on the original path.

Depth and feedback time commit through completion. Compute measures GPU time
per dispatch. The fifth process for each workload records a [diagnostic trace](../pass_timeline.md)
outside the timing samples. The CSV counts logical barriers, whereas the
feedback probe counts FastSync calls actually emitted. Passing these checks
establishes coverage and correctness, not a minimum speedup or a game score.

## Check A829 memory traffic

```sh
tools/validate memory build/out --out build/runs/memory
```

Use this short gate when changing GMEM or UBWC. It lets the normal scheduler
choose the render path. Each ABBA group changes one policy on a single signed
driver. The render probes also capture one untimed trace of each arm. The
tests check what was emitted, not just which settings were requested.

* **Restore cost** (`NATIVE_METAL_A829_GMEM_COST`, default on): with a loaded
  compressed D32 attachment and a small draw count, the 45- and 68-tile
  probes should switch to direct rendering. A 24-draw control stays tiled.
  Four disjoint corner updates on one color target should keep hardware
  binning but touch only 4 of 15 tiles. Check pixels in the gaps too.
* **Depth lifetime** (`NATIVE_METAL_DISABLE_A829_RO_DEPTH_STORE=1` disables
  the optimization): bit 6 (LOAD) and bit 1 (LRZ) stay set in both arms.
  Bit 7 (physical depth store) clears only on the read-only group. The
  subsequent compute readback checks every color/depth pair. The API's
  store contract is unchanged. Skipping a full 2560×1440 D32 transfer
  avoids 14,745,600 logical bytes, not necessarily that many DRAM bytes.
* **Sampled Shared textures** (`NM_A829_SAMPLE_UBWC=1`, opt-in): compare
  the GPU sampling time with CPU upload, partial update and readback costs.
  The unoptimized control must stay linear. Do not enable this mode solely
  on a faster sampling result. For pool reinitialization use the separate
  desktop resize probe in the tablet gate; `NM_GEN8_UBWC_SINGLE_CLEAR=0`
  restores the earlier double clear for comparison.

## Decide whether a change helped

Use a quiet tablet with pass profiling off. Compare only complete runs with matching kernel,
boot flags, workload order, compiler coverage, brightness and board power/clock settings.
The comparator rejects background activity, initial GPU utilization over 10%, and a starting
TSENS gap of 4 °C or more. It applies the board's precondition rules before reporting deltas.
Positive deltas mean higher cost. Optional `--max-regression-pct N` fails on median or peak
increases over N%; p95 remains visible. Phase duration includes launch/transport and is not GPU time.
Use A/B/B/A interleaving for a performance decision; rerun noisy pairs, not the fastest sample.
A process-local pass cannot establish WindowServer pacing, suspend/resume or whole-system power.
Use the board's daily workload and RAM boot workflow for those changes before promotion.

```sh
tools/validate import baseline.3dmark-result candidate.3dmark-result gb.log
python3 tools/pass_timeline.py gpu.trace --result sampled.3dmark-result --csv passes.csv
```

Import is offline. The original 3DMark archives on kernel `f735caed-210bff6f` compare
`3dfb34b` with `d062b0f`: Steel Nomad Light 246 → 936 and Wild Life Extreme 837 → 3310.
System information was null and the app flagged validation; use only as local evidence,
not as scores for this branch. [Sampled traces](../pass_timeline.md) diagnose pass costs;
do not mix their scores with uninstrumented runs. Geekbench 7 requires all 11 Metal workloads
and a valid score. A validation failure disqualifies the run.

## What landed and what stays separate

| Area | Selection and regression check |
|---|---|
| Compiler and dispatch | GPU series through `9fde911`: IR3 scheduling, AIR guarded reads, packed groups, wide indices, loops, alias variants. Preserve geometry and exact CPU comparisons. |
| Memory and encoding | Sparse descriptors, context registers, view/lease safety, deferred UCHE drains, negotiated resume hints. Mesa patches 0022–0024 bound liveness and copy-propagation memory. No speculative barrier removal. |
| Graphics | Path scheduling and reuse; selected profiling and feedback changes from `ff08e6f` through `0e69432`. Retain strict ordering for overlapping MRT feedback and conservative paths for MSAA/layers. |
| Desktop | Adapt the verified UBWC restore part of `2361444` to the current pool. Use the negotiated IOSurface lock contract, not the earlier duplicate-wait experiment. |
| Mip writes | The old eight-output workload exposed a four-texture regression. Use unclaimed compute texture ranges after the four dedicated ranges; check sparse bindings, stale slots, PSO changes, argument buffers and cache replay. Exhaustion fails compilation. |

Compute ICB on A829 remains opt-in: a replay that loses texture bindings is not safe as a default.
Keep NPU experiments, diagnostic branches and unverified feature flags out of this baseline.
Apple family 7 capability changes require separate device evidence.

### A829: large clears and sampled texture layouts

For a large direct-rendering pass, compare the default with
`NATIVE_METAL_GENERIC_CLEAR=0` (A2D). The automatic path requires a single
layer and sample, full-size attachments, at least 2560 × 1440 pixels, no
resolve or stencil, and supported formats. An explicit `1` continues to
request generic clears more broadly. In `nmv2-w5-clear`, `on` reports the
forced setting; compare the **hw** counter delta to check actual selection.

Owned, sampled-only RGBA8Unorm mip chains use TILE6_3 by default for
single-sample, single-layer Shared 2D images at least 1024 pixels on each
axis, with GPU optimizations allowed. Set `NM_A829_DIRECT_TILED=0` to
disable automatic RGBA8 tiling and use the original staging path for
explicitly tiled RGBA8 images. `NATIVE_METAL_DISABLE_TILED_MIPS=0` still
forces eligible RGBA8 mip chains, including smaller or private images.
Single-level volumes remain opt-in with `NATIVE_METAL_DISABLE_3D_TILED=0`.

For the same large Shared 2D shapes, BC4_RUnorm, BC5_RGUnorm and
BC7_RGBAUnorm_sRGB use direct block transfers and tiled sampling. Use
`NM_A829_TILED_BC=0` to compare with the original linear layout.
`NATIVE_METAL_DISABLE_TILED_MIPS=1` disables both
2D paths. With `NATIVE_METAL_LOG_TEX_LAYOUT=1`, check `[NM-TEX-LAY]`
(T63 vs LIN), `[NM-TEX-CPU]` (direct transfers), and an
`allowGPUOptimizedContents=NO` linear control. Build `tiled_mips.mm` and
`tiled_bc.mm` from `tools/nm-gpubench/tests` with the isolated driver
header. The former uses a 2048 × 273 image: force both tiled mips and
`NM_A829_DIRECT_TILED=1` to exercise both bank bits and the narrow tail.
Run `tiled_bc --views` with both large image paths enabled to compare
rebased RGBA8 sRGB and BC7 linear views down to the 1×1 mip. With no
arguments, the BC probe checks unmodified block bytes and shader colours,
then measures straight and oblique trilinear reads after at least 120 ms
of command-buffer warm-up per mode. Compare uploads and readback
separately from repeated sampling.

### A829: check fragment and compute decisions separately

Build the probes in `tools/nm-gpubench/tests` with the isolated driver
header. Use separate processes with `NM_GPU_TIMESTAMPS=1`, disk and seed
caches disabled, and alternate off/on/on/off. Test one switch at a time.

| Probe | Optimization | Control |
|---|---|---|
| `fragment_bits` | Fold exact bit exchanges | `NM_AIR_NO_BITREV_FOLD=1` disables |
| `fragment_bits --gather` | Select compact native offsets for read-only fields | `NM_AIR_FS_GLOBAL_ADDR=0` disables |
| `fragment_demote` | Move a legal transparent-fragment discard before independent work | `NM_AIR_NO_EARLY_DISCARD=1` disables |
| `guarded_window` | Reuse constant fields in a loop after a dominating access | `NM_AIR_GUARDED_WINDOWS=0` disables |
| `fragment_bits --cases` | Reuse an integer case predicate, including when other arms collide | `NM_AIR_FS_SELECT_FOLD=0` disables |
| `fragment_bits --loop` and `--loop-hot` | Restrict motion of loop-invariant expressions to reduce register pressure | Automatic for matched case maps only. `NM_AIR_FS_LOOP_PRESSURE=1` expands to other eligible loops; `=0` disables this retry. |
| `loop_sample` | Overlap arithmetic with conditional sampling and simplify narrow layer conversions | `NM_AIR_LOOP_SAMPLE=1` opts in |

The discard probe checks three attachments both with and without discarded
pixels. The compute probes check zero and one trip before timing longer
loops in groups of eight after 1.2 seconds of warm-up. Use the reported
per-dispatch distribution alongside the output checks. A shorter program
can still be slower when a branch is frequently taken.

### Measure an encoder with the A829 always-on clock

Build the isolated probe from the repository root with the same signing helper
as the other tablet checks:

```sh
PYTHONPATH=tools/validation python3 - <<'PY'
from build import HERE, compile_probes
from pathlib import Path
compile_probes(Path("build/counters"), True, {"a829_counters": HERE / "cases/a829_counters.mm"})
PY
```

Under the board's exclusive UI lease, stage `a829_counters` next to the
signed candidate bundle in a private directory on OPD2515. Run each command
there in a fresh process, with the usual tablet health checks before and after:

```sh
export OPD_BUNDLE="$PWD/NMAdrenoMetal.bundle" NM_NPU_OFFLOAD=0
unset NM_A829_PERF_COUNTERS NM_A840_PERFCTR
./a829_counters --expect-off
NM_A829_PERF_COUNTERS=1 ./a829_counters
```

Expect `PASS A829 timestamp checked=65536` with positive `ticks` and
`unavailable=10`. The probe compares every output word against the CPU, bounds
the GPU interval by commit through completion and checks every unavailable slot.
A missing, frozen or reset timestamp fails the run.

For a different workload, call the private
[`nm_sampleA829Counters`](../../objc/NativeAdrenoMetalV2/NMV2A829Counters.h)
on its command buffer before opening the first encoder and after ending the
last encoder of interest. Read the two returned buffers after successful
completion. Only explicit markers insert idle waits and reads. They change
timing; keep these runs separate from benchmarks. The method returns nil
in WindowServer, with encoder tracking disabled, inside an encoder or with
`NM_A840_PERFCTR=0`. It does not expose `MTLCounterSampleBuffer`.

Only the 19.2 MHz `CP_ALWAYS_ON_COUNTER` is verified on OPD2515. The kernel's
`kGen890Protect` table in `Opd2515GpuProbe.cpp` forbids all ten generic selector
writes. Although `coreProgramRegs` selects `CP_ALWAYS_COUNT` in CP[0], its value
stayed at `0xf6db3f487afd165c` across a correct dispatch while the timer advanced
1,537 ticks. The driver therefore skips that read and writes `UINT64_MAX` to
all ten event slots in the 88-byte sample. Busy cycles, utilization and memory
traffic cannot be inferred from the elapsed ticks.
