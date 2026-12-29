# Finding expensive passes on Adreno 829

For a diagnostic RAM boot add `nm-tl=MyRenderer` to the boot arguments.
A trailing `+` requires a nonempty suffix: `nm-tl=MyApp+` selects
`MyAppRenderer` but not `MyApp`. Check the boot argument length before
packing. For one shell-launched program use:

```sh
NATIVE_METAL_PROFILE_PASSES=timeline NATIVE_METAL_PROFILE_PASSES_EXT=1 ./MyRenderer
```

Copy the process's `$TMPDIR/nm-gpu-<pid>-<unix_ms>.trace` to the host after it exits.
To exclude initialization from a 3DMark run, supply the original local result:

```sh
python3 tools/pass_timeline.py run.trace --result run.3dmark-result --csv passes.csv
```

The sampler selects two seconds of submits in every five by wall clock and
skips concurrent users of the timestamp buffer. GPU durations use the 19.2 MHz
always-on counter. Pass boundaries insert idle waits and the reader waits for
the submission fence. Compare throughput with sampling **off**.
The report counts complete batches by submit time. Percentages use sampled
batch GPU time, not application wall time. Binning and tiled drawing are
disjoint. Between-pass time includes setup and synchronization; it is not a
measurement of barriers alone. A pass signature may cover several pipelines.
Render register counts and instruction length are maxima, not per-draw costs.
A private storage flag is not a count of spills.

Each B line contains Unix ms, submit id, start/end ticks, CPU microseconds
(plan, serialization, emission, clean and submit), bytes cleaned, command
count and slot count. Each P line contains kind, start/end ticks, width,
height, draw count, MRT count, tile count, flags, first colour format, depth
format and shader stats. Direct compute replaces width/height/draws with
group counts and colour format with threads per group. Flag bits 0/1 record
VSC and LRZ, bits 2/3/5 depth presence and colour/depth UBWC. See
`pack_rp_prof_flags` and the sysmem pass setup for the remaining bits.

## Separate setup time from drawing

For a short process, use `NATIVE_METAL_PROFILE_PASSES=diagnose` instead of
`timeline`. This bypasses the two-in-five sampling window and adds a GPU
timestamp before sysmem setup. Concurrent users of the buffer can still be
skipped. The summary splits `setup` out of `between`. Transition gaps and
CSV `gap_ms` still include setup; do not add `setup_ms` to them. A missing
setup timestamp leaves the CSV field empty, not zero.

The reader accepts older B/P files. New captures append one D line per P:

```text
D setup_tick barriers_before barriers_in_pass first_pipeline binds reads writes fetch_draws overlap_draws drains lrz_draws lrz_veto cs_key cs_name
```

* For sysmem, `first_pipeline` is the first bind's payload offset within this
  batch. Use `binds` to distinguish offset zero from no bind. The read and
  write fields are unions of attachment masks across binds. Fetch draws
  include both disjoint reads and same-attachment feedback; the latter also
  count toward `overlap_draws`. Barrier commands and separately emitted
  feedback drains count different things. A zero drain count can mean that
  an adjacent barrier already performed the necessary synchronization.
* `lrz_draws` counts draws with the LRZ enable bit set, not fragments culled.
  `lrz_veto` can report multiple reasons for a pass that did not start LRZ.
* Direct compute dispatches use a 16-byte pipeline cache key and a display
  name (up to 63 UTF-8 bytes, hex encoded). A dash denotes an unavailable
  value. The summary groups by key, name, dispatch shape and shader stats,
  then reports the median and nearest-rank p95. Neither a GPU address nor
  an entry name alone identifies a compiled variant.

These are command-processor timestamps and command-stream observations.
They do not measure SP/TP utilization, DRAM traffic or time stalled on a
particular barrier.
