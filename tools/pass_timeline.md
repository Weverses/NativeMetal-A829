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
