#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Summarise a NativeMetal timeline, optionally restricted to an archived workload's active interval."""
import argparse
from collections import Counter, defaultdict
from statistics import median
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


EXTRA = "setup_tick barriers_before barriers_in_pass first_pipeline binds reads writes fetch_draws overlap_draws drains lrz_draws lrz_veto".split()
VETO = ("disabled", "feedback", "barrier", "msaa_prepass", "no_tracker", "sample_or_layer", "load_miss", "other")


def batches(trace, *, details=False):
    batch = None
    rows = []
    with trace.open() as f:
        for line in f:
            key, *words = line.split()
            if key == "D":
                if len(words) != len(EXTRA) + 2 or not rows or len(rows[-1]) != 12:
                    raise ValueError(f"malformed pass details: {line[:80]}")
                label = "" if words[-1] == "-" else bytes.fromhex(words[-1]).decode("utf-8", errors="replace")
                props = dict(zip(EXTRA, map(int, words[:-2])))
                rows[-1] += (dict(props, cs_key=words[-2], cs_name=label),)
                continue
            data = tuple(map(int, words))
            if key == 'B' and len(data) == 12:
                if batch:
                    yield batch, rows if details else [r[:12] for r in rows]
                batch, rows = data, []
            elif key == 'P' and len(data) == 12 and batch:
                rows.append(data)
            else:
                raise ValueError(f"malformed trace record: {line[:80]}")
    if batch:
        yield batch, rows if details else [r[:12] for r in rows]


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
    gaps = Counter()
    switches = Counter()
    dispatches = defaultdict(list)
    activity = Counter()
    limits = Counter()
    for batch, rows in batches(args.trace, details=True):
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
                previous = "submit"
                for k, a, b, w, h, draws, mrt, tiles, flags, c, ds, stats, *aux in rows:
                    name = kind_name(k, flags)
                    totals[name] += b - a
                    prop = aux[0] if aux else {}
                    label = f"{name}:{w}x{h}:{mrt}"
                    if k == 3:
                        label += ":" + str(c)
                    transition = (previous, label)
                    gaps[transition] += a - last
                    switches[transition] += 1
                    previous = label
                    setup = prop.get("setup_tick", 0)
                    if setup and not last <= setup <= a:
                        raise ValueError(f"setup outside pass gap: submit {seq}")
                    setup_ms = (a - setup) / TICKS_PER_MS if setup else None
                    totals['setup'] += a - setup if setup else 0
                    totals['between'] += (setup or a) - last
                    gap_ms = (a - last) / TICKS_PER_MS
                    last = b
                    if k == 2 and prop:
                        for field in ("fetch_draws", "overlap_draws", "drains", "lrz_draws", "barriers_in_pass"):
                            activity[field] += prop[field]
                        activity["draws"] += draws
                        if flags & 4:
                            activity["depth_passes"] += 1
                            activity["lrz_started"] += bool(flags & 2)
                            for bit, reason in enumerate(VETO):
                                if prop["lrz_veto"] & (1 << bit):
                                    limits[reason] += 1
                    if k == 3:
                        dispatches[(prop.get("cs_key", "-"), prop.get("cs_name", ""), w, h, draws, c, stats)].append((b - a) / TICKS_PER_MS)
                    shape = (name, w, h, mrt, c, ds, flags)
                    shapes[shape] += b - a
                    counts[shape] += 1
                    detail.append((ms, seq, name, (b-a)/TICKS_PER_MS, w, h, draws, mrt, tiles,
                                   flags, c, ds, stats & 63, (stats >> 6) & 63,
                                   (stats >> 17) & (255 if k in (1, 2) else 1023), (stats >> 12) & 1, stats,
                                   gap_ms, setup_ms, *[prop.get(f) for f in EXTRA[1:]], prop.get("cs_key"), prop.get("cs_name")))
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
    if activity:
        print("Sysmem:", dict(activity))
        print("LRZ exclusions (can overlap):", dict(limits))
    print("Top transition gaps (include setup; not just waits):")
    for transition, cost in gaps.most_common(5):
        print(f"{switches[transition]:6d} x {cost / TICKS_PER_MS / switches[transition]:8.3f} ms", *transition)
    if dispatches:
        print("Compute by PSO / grid / stats: n, total_ms, median_ms, p95_ms (nearest rank)")
        for key, samples in sorted(dispatches.items(), key=lambda p: -sum(p[1]))[:8]:
            p95 = sorted(samples)[(95 * len(samples) - 1) // 100]
            print(f"{len(samples):6d} {sum(samples):9.2f} {median(samples):8.3f} {p95:8.3f}", *key)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow("unix_ms submit kind ms width height draws_or_z mrt tiles flags c0_or_threads depth full half_or_shared instrlen pvt stats gap_ms setup_ms".split() +
                            EXTRA[1:] + ["cs_key", "cs_name"])
            writer.writerows(detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--result", type=Path, help="Use WORKLOAD_STARTED..WORKLOAD_COMPLETED, by submit time")
    parser.add_argument("--csv", type=Path, help="Write all decoded pass intervals")
    report(parser.parse_args())
