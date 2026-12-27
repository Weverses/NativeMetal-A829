# NativeMetal batch profiler (Adreno 829)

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

By default an idle gap **over one second** between the last completion and
the next commit starts a phase. To use your program's log instead, pass
`--phases starts.txt`, with increasing Unix seconds and names, e.g.:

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

Little endian. The 32-byte header is `<8sQQQ`: `NMPROF1\0`, 19,200,000 Hz,
uptime ns and Unix ns. Each 72-byte record is `<6Q6I`:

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
