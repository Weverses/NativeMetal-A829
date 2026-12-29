#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Summarise a NativeMetal timeline, optionally restricted to an archived workload's active interval."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import zipfile

TICKS_PER_MS = 19200


def interval(path):
    if not path:
        return 0, float("inf")
    with zipfile.ZipFile(path) as z:
        result = json.loads(z.read("Result.json"))
    base = result["startTime"]["msSinceEpoch"]
    events = {e["eventType"]: base + e["msSinceStart"] for e in result["events"]}
    return events["WORKLOAD_STARTED"], events["WORKLOAD_COMPLETED"]


def batches(trace):
    batch = None
    rows = []
    with trace.open() as f:
        for line in f:
            key, *words = line.split()
            data = tuple(map(int, words))
            if key == 'B' and len(data) == 12:
                if batch:
                    yield batch, rows
                batch, rows = data, []
            elif key == 'P' and len(data) == 12 and batch:
                rows.append(data)
            else:
                raise ValueError(f"malformed trace record: {line[:80]}")
    if batch:
        yield batch, rows


def kind_name(kind, flags):
    if kind == 1:
        return 'tiles-VSC' if flags & 1 else 'tiles-noVSC'
    return {2: 'sysmem', 3: 'compute', 4: 'blit', 5: 'indirect', 6: 'binning'}[kind]


def report(args):
    lo, hi = interval(args.result)
    totals, shapes, counts = Counter(), Counter(), Counter()
    ticks = skips = n = commands = clean_bytes = 0
    cpu = Counter()
    detail = []
    for batch, rows in batches(args.trace):
        ms, seq, start, end, plan, ser, emit, clean, submit, size, cmds, slots = batch
        if not lo <= ms < hi:
            continue
        last = start
        for _, a, b, *_ in rows:
            if not last <= a <= b <= end:
                break
            last = b
        else:
            if start > 0 and end >= start and len(rows) < 512:
                n += 1
                ticks += end - start
                commands += cmds
                clean_bytes += size
                cpu.update(dict(plan=plan, ser=ser, emit=emit, clean=clean, submit=submit))
                last = start
                for k, a, b, w, h, draws, mrt, tiles, flags, c, ds, stats in rows:
                    name = kind_name(k, flags)
                    totals[name] += b - a
                    totals['between'] += a - last
                    last = b
                    shape = (name, w, h, mrt, c, ds, flags)
                    shapes[shape] += b - a
                    counts[shape] += 1
                    detail.append((ms, seq, name, (b-a)/TICKS_PER_MS, w, h, draws, mrt, tiles,
                                   flags, c, ds, stats & 63, (stats >> 6) & 63,
                                   (stats >> 17) & (255 if k in (1, 2) else 1023), (stats >> 12) & 1, stats))
                totals['tail'] += end - last
                continue
        skips += 1
    print(f"{n} batches ({skips} incomplete), {commands} commands, {ticks/TICKS_PER_MS:.1f} ms GPU")
    if not ticks:
        raise SystemExit("No complete GPU intervals in this time range.")
    print("CPU ms:", {k: round(v/1000, 2) for k, v in cpu.items()}, "clean MB", round(clean_bytes/1e6, 2))
    for name, t in totals.most_common():
        print(f"{name:14s} {t/TICKS_PER_MS:9.2f} ms {100*t/ticks:5.1f}%")
    print("Top signatures: kind width height mrt c0_or_threads depth flags")
    for shape, t in shapes.most_common(18):
        print(f"{100*t/ticks:5.1f}% {counts[shape]:6d} x {t/TICKS_PER_MS/counts[shape]:8.3f} ms", *shape)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow("unix_ms submit kind ms width height draws_or_z mrt tiles flags c0_or_threads depth full half_or_shared instrlen pvt stats".split())
            writer.writerows(detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--result", type=Path, help="Use WORKLOAD_STARTED..WORKLOAD_COMPLETED, by submit time")
    parser.add_argument("--csv", type=Path, help="Write all decoded pass intervals")
    report(parser.parse_args())
