# A829 compute fetch-window A/B

Use separate processes with the same bundle and an otherwise identical environment.
`NM_AIR_FETCH_WINDOW=0` keeps Mesa's eight-fetch preference (default).
`NM_AIR_FETCH_WINDOW=1` tries four on register-limited W64 programs below half
residency. The scheduler defers additional producers; it never inserts a dependency
or a wait. The compiler keeps a spill-free trial only if it gains a wave pair, adds
at most one (sy), grows the expanded body by at most 1/32, and lowers
`(instructions + sstall + systall) / max_waves`. This is a static filter.
Check elapsed GPU time before enabling it more broadly.

`NM_IR3_TUNE=max=4` forces Mesa's four-fetch preference for comparison, bypassing
the automatic trial. The automatic policy has its own compiler revision suffix
`-fetch-window`. To see individual accepted trials in a cold run, set
`NATIVE_METAL_LOG_W128=1` and look for `FETCH-WINDOW`. Other fallbacks can still
replace an intermediate program; inspect the final profile.

## Host compiler and cache

From the repository root, with a matching bundle build in `build/out`:

```sh
d=$(mktemp -d)
xcrun --sdk macosx clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal \
  -DNM_FETCH_SAVE_LIBRARY tools/nm-gpubench/tests/fetch_window.mm -o "$d/export"
"$d/export" "$d/fetch.metallib"
PYTHONPATH=tools/validation python3 -c 'from air import compile_test; from pathlib import Path; import sys; compile_test(Path("build/out"), "test_air_fetch_window", Path(sys.argv[1]))' "$d/check"
"$d/check" "$d/fetch.metallib" "$d/cache"
```

The Mac-only export uses the runtime library serializer on macOS 26C5035r.
The host check compares profiled, cold and warm machine code and reflection in a shared
cache directory. Both 20-tap kernels should choose the forced variant; the 16-tap
control should retain the baseline despite the forced variant's register saving.

## GPU measurement

Build `fetch_window.mm` without the export define. Use the same flags and signing as
`mrt_feedback.mm` in `tools/validation/build.py` for OPD2515. Run the signed executable
with `OPD_BUNDLE` pointing to the test bundle and `NM_GPU_TIMESTAMPS=1`.
Compare 0/1/1/0 under matched clocks. Each kernel checks all four channels of
131,072 outputs and a trailing sentinel after every batch. Inputs and products are
exactly representable in FP32. Each reported median is nine batches of four
dispatches, after a warm-up batch, in microseconds per dispatch.
