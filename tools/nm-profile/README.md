# NativeMetal GPU profiler (Adreno 829)

Set `NM_PROFILE` on the program using the plug-in. Give it a **new, writable file**
per process. Let the program exit normally before copying the trace to the Mac.

```sh
NM_PROFILE=/tmp/plain.nmp tools/nm-gpubench/out/nm-gpubench \
  --only pass_fusion_plain_1k --warmup 5 --iters 60 --json /tmp/plain.json
python3 tools/nm-profile/report.py plain.nmp
```

The first command runs on the tablet. The second uses only Python's standard
library. Leave `NM_PROFILE` unset for the normal driver. The profiler doesn't
change Metal's GPUStartTime or GPUEndTime; read CP timing from the trace.

## Which compute pipelines take the most time?

Use level 2 on a compute workload. The optional disassembly directory should
be new or empty. The driver creates its last component if needed.

```sh
NM_PROFILE=/tmp/run.nmp NM_PROFILE_LEVEL=2 NM_PROFILE_DISASM=/tmp/run-isa ./my-compute-program
python3 tools/nm-profile/report.py run.nmp --phases starts.txt
```

**Level 2 serializes dispatches.** Use level 1 for normal overlap and
throughput. Each CP_EXEC_CS or CP_EXEC_CS_INDIRECT gets a counter pair
with idle waits; the measured interval includes the trailing wait and
counter ordering, not pipeline binding or argument setup. The CP snapshots
indirect arguments at execution. Per phase, the top twenty pipelines are
ranked by total measured ticks, with share of **all timed compute dispatches**,
mean time per call, and a breakdown by grid (threads) and threadgroup size.
A pipeline ID such as `p000007` maps to `p000007.ir3`. Different compiled
specializations can share a name. IDs are local to a run.

Level 2 bypasses the AIR shader cache for compute, even without disassembly.
Allow cold compilation; do not combine with `NATIVE_METAL_AIR_CACHE_ONLY=1`.
The selected variant supplies IR3's instruction count (including repeats
and NOPs), register footprints, maximum resident waves, constant length
in vec4s, allocator spill bytes per fiber before hardware padding, and
static instruction counts. `isam` excludes `isam.v`. The opcode and (sy)/(ss)
counts exclude the preamble; they are not dynamic traffic or stall cycles.
No hardware performance counter selection is required.

## Phases and interpretation

By default an idle gap **over one second** between the last completion and
the next commit starts a phase. Pass `--phases run.log` for a program log
with lines like `[4729.096] Running Warm-up` timestamped in **uptime seconds**
(`CLOCK_UPTIME_RAW`). Other output in that log is ignored. Alternatively
pass `--phases starts.txt` with increasing **Unix seconds** and names, e.g.:

```text
1798300000.012 Warm-up
1798300001.376 Main loop
```

The commit assigns the whole command buffer to a phase. Wall time spans
first commit to last completion, not the distance between markers. The header
maps UTC to uptime once; avoid sleep or changing the system clock during a run.

- **Busy** is the union of this process's measured GPU intervals. A batch
  starts after the initial IB preamble and ends after the final idle wait.
  Preemption and waits inside an interval count. This is not a chip-wide
  utilization counter. Gaps between split submissions are not GPU work.
- **Waiting for CPU** is the part of each gap before any upcoming batch
  entered upload. This excludes the initial start, last completion, upload
  itself and gaps with work already submitted. It can include application
  pacing and dependencies. **Completion** is the mean delay from a CB's
  last GPU end to its CPU completion status, before client callbacks.
- Neither clock's origin is assumed. The report intersects the possible
  offsets implied by upload ≤ GPU start and GPU end ≤ completion for every
  batch in a phase, with one tick of rounding tolerance. Ranges use both
  extremes. An empty intersection means the clocks cannot be aligned.
- Counts refer to planned GPU commands (including indirect work and hazard
  barriers), not API calls, hardware packets, CPU copies or per-tile replays.
  Level 1 has no pipeline timings or extra waits between dispatches.

## Trace format

Little endian. The 32-byte header is `<8sQQQ`: `NMPROF1\0` or `NMPROF2\0`, 19,200,000 Hz,
uptime ns and Unix ns. Level 1 consists of 72-byte batch records (`<6Q6I`):

```text
cb_id commit_ns upload_begin_ns gpu_start_ticks gpu_end_ticks complete_ns
dispatches draws blits barriers status parts
```

A split CB has one record per GPU batch sharing the same ID, commit,
completion and part count. File order need not be submission order. Status:
0 sampled, 1 empty, 2 missing samples, 3 failed, 4 dropped (ID holds the
loss count). Empty CBs keep normal fence elision. A failed fence never
recycles GPU-owned storage. If the writer falls behind it reports loss
rather than blocking submission. A forced exit can lose buffered records.

For individual batches, `report.read_trace(pathlib.Path(...))` returns
`(rows, unix_minus_uptime_ns)`; each row is a named tuple with CP times
converted to ns, **still on their own clock**.


Level 2 uses `<II` frames (kind and payload bytes). Kind 2 is a pipeline:
`<Q16I` (ID, instructions, full registers, half registers, max waves, spill
bytes, constlen, isam, isam.v, ldib, ldg, ldl, stl, stib, stg, sy, ss)
followed by the UTF-8 name. Kind 1 is a batch record followed by its
ordered dispatches. Each `<3Q8I` holds ID, start and end ticks, three grid
dimensions, three group dimensions, indirect flag and a reserved word.
Indirect grids are stored as group counts; the report converts to threads.

`report.read_profile(path)` returns the batch rows, epoch offset, exact-mode
flag, pipeline dictionary and dispatch lists keyed by command-buffer ID.
Dispatch times are raw ticks. Zero pairs mean missing samples.
