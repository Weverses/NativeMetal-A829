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

After the tablet gate, run the focused A829 checks with the same board and build:

```sh
tools/validate tuning build/out --out build/runs/tuning
```

Each workload runs in separate processes, in ABBA then BAAB order. A disables the
change and B enables it on the **same signed driver**. The other two changes stay
off. This is not a comparison of two releases. The runner forces system memory,
disables the shader caches and NPU offload, verifies the loaded bundle and checks
the output before recording times. Each metric compares the median of four run
medians per mode. A negative change means less time. Keep the individual samples
in `report.json` when judging clock changes or outliers.

| Workload | Default policy and reference switch | What must happen |
|---|---|---|
| Depth | Early LRZ in a qualifying single-sample D32 MRT pass with at most 16 KiB of command headers; `NATIVE_METAL_A829_LRZ_PREFIX=0` disables the prefix. | Both depth directions match readback. LRZ covers two visible and 32 hidden draws, then stops before feedback. |
| Feedback | Reuse the immediately preceding full FastSync; `NATIVE_METAL_A829_FBD_REUSE=0` disables reuse. | Keep the barrier and final ME wait. All 7,168 standalone drains disappear without changing the 11,010,048 checked pixels. |
| Compute | [Fetch-window selection](../nm-gpubench/tests/fetch_window.md); `NM_AIR_FETCH_WINDOW=0` disables the extra trial. | Only the long buffer kernel selects the wider window in the three-kernel workload. The texture, short buffer and high-residency filter controls keep the original schedule. |

The ordinary tablet gate also checks that the 770-draw MRT workload stays on
the original path. In trials that pass saw higher submit-to-completion p95
without lower GPU time. The budget limits only the optional mixed-pass scan;
it does not change LRZ eligibility for ordinary passes without feedback or barriers.

Depth and feedback measure commit through completion; compute measures GPU time
per dispatch. The ninth run of each workload records a [diagnostic trace](../pass_timeline.md)
outside the timing samples. Inspect the resulting `.timeline` and `.csv` for setup,
LRZ, barriers, draw counts and compute variants. A passing run validates paths and
outputs, not a minimum speedup or a game score.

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
