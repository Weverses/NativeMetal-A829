# A829: one framebuffer fetch at the end of a 4K render pass

Use `tail_fetch 3 load` and `tail_fetch 6 clear` to compare the render paths for
the two common 3840 × 2160 pass shapes in a Wild Life Extreme trace. The probe
uses synthetic geometry and shaders, not the game or its scoring logic.

| Command | Trace passes | Draws including fetch | First color | Geometry writes | Final reads → writes |
|---|---:|---:|---|---:|---|
| `3 load` | 444 | 64 | RGBA16Float, clear/discard | 3 | 3 → 4 |
| `6 clear` | 450 | 414 | R32Uint, clear/store | 63 | 39 → 16 |

Masks are decimal, with bit 0 for color 0. The draw counts are the trace
medians. Only the first color format was recorded; the probe uses RGBA8Unorm
with clear/store for the others. Both use a stored Depth32Float attachment.
The second argument selects its load action. `load` seeds depth to 0.5 once in
a separate command buffer, then loads the previous depth; `clear` starts each
frame at 1. All attachments are private and single-sampled.

## Build and compare

From the repository root on the Mac:

```sh
PYTHONPATH=tools/validation python3 - <<'PY'
from build import ROOT, TOOLS, compile_probes
source = {"tail_fetch": TOOLS / "nm-gpubench/tests/tail_fetch.mm"}
compile_probes(ROOT / "build/tablet", True, source)
compile_probes(ROOT / "build/reference", False, source)
PY
build/reference/tail_fetch 3 load
build/reference/tail_fetch 6 clear
```

Stage the signed `build/tablet/tail_fetch` alongside the candidate bundle in
the [isolated tablet test directory](../../validation/README.md#run-the-gates).
Run these there with `OPD_BUNDLE` set to the absolute path of that bundle:

```sh
./tail_fetch 3 load
./tail_fetch 6 clear
./tail_fetch 3 load --overlap
./tail_fetch 6 clear --overlap
```

By default the A829 compares estimated attachment traffic for direct and
tiled rendering. As in Turnip's bandwidth mode, count clears on the direct
path and loads/stores on the tiled path. Without sample queries, use a
single scissor-limited layer for the producers and another for the final
draw. Include destination reads for blending. Prefer direct rendering for
opaque geometry without a depth prepass: compressed clears need not touch
all the data, and binning would repeat vertex work. Event-free leading
waits and trailing signals stay outside the tile loop; a mid-pass fence
blocks promotion. `NM_A829_TAIL_FETCH=0` keeps the old route; `=1` requests tiling
only for proven disjoint terminal reads that also pass the VSC and buffer
checks. Neither value overrides explicit system-memory preference.
`NATIVE_METAL_A829_TAIL_LRZ=0` independently disables the new depth proof.

Compare off/on/on/off in separate processes on the same bundle, changing only
the driver switch under test. Leave forced system memory, pass profiling and
tracing off for timing. Keep GPU timestamps enabled. Repeat with tracing only
to inspect draw masks and the single automatic fetch barrier; the program
issues no explicit barrier.

* `--overlap` adds the destination green channel to the result, changing the
  read masks to 7 and 55. These are genuine read/write overlaps. A path that
  requires disjoint inputs and outputs must not select them.
* `6 clear --unorm` replaces R32Uint with RGBA8Unorm to isolate integer-fetch
  problems. It does not replace the R32Uint result.

## Distinguish LRZ reuse from a new LRZ image

With a driver that exports the A829 tail LRZ counters, compare
`NATIVE_METAL_A829_TAIL_LRZ=0` and `1`. Both `seeds` and `reuses` are deltas
over just the nine timed passes, excluding the depth prepass and warm-up.

| Command | Expected with tail LRZ enabled | Check |
|---|---|---|
| `3 load --read-only` | `seeds=0 reuses=9` | A separate command buffer clears depth to 1 and writes 0.5 with a full-screen Less draw. Geometry uses LessEqual without writes. Every stored depth must still be 0.5. |
| `6 clear --opaque` | `seeds=9 reuses=0` | Disable blending on all six targets. Only the last visible layer contributes in each region. |
| Either command with `--overlap` | `seeds=0 reuses=0` | Self-feedback must not take the disjoint tail path. |
| Original `3 load` | `seeds=0 reuses=0` | The depth-writing prefix follows a clear-only seed. |

With tail LRZ disabled, check for two zero counters. An older bundle reports
`tail_lrz=unavailable`, which cannot demonstrate selection or rejection.

## Read the result

The prefix draws seven layers of 128-triangle indexed meshes in nine or 59
regions. By default six layers pass the depth test and blend additively,
except that the six-target first color is replaced. The far layer reaches the five-pixel
gutters only with cleared depth. One full-screen triangle reads colors 0/1
or 0/1/2/5 and writes 2 or 4. On the final timed frame a separate blit reads
back that output and depth. The CPU checks all four bytes and exact depth
at each of 8,294,400 pixels, including gutters and the unused sixtieth region.
Require exit 0 and `wrong=0 wrong_depth=0`.

After at least three warm-up frames and 120 ms of accumulated GPU time, all
runs use the same nine frame tags. `gpu_samples_ms` lists the nine Metal GPU
intervals in order; `gpu_ms` is their median. `submit_wait_ms` is the median
wall time from commit to completion, excluding encoding. Setup, warm-up,
readback and validation are outside both measurements.

On the tablet, `gmem` and `sysmem` count emitted render passes for those nine
frames only. `vsc` counts GMEM passes with hardware binning; `unbinned` counts
those without it. Require `gmem=9 sysmem=0 vsc=9 unbinned=0` before attributing
a result to the binned tile path. The Mac reference checks pixels and reports
`counters=unavailable`.
