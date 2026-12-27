#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Report NativeMetal level 1 command-buffer timing (standard library only)."""

import argparse
from bisect import bisect_right
from decimal import Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path
import struct
from typing import NamedTuple

HEADER = struct.Struct("<8sQQQ")
RECORD = struct.Struct("<6Q6I")
SAMPLED, EMPTY, MISSING, FAILED, DROPPED = range(5)
SECOND = 1_000_000_000


class Batch(NamedTuple):
    cb: int
    commit: int
    submit: int
    start: int
    end: int
    complete: int
    dispatches: int
    draws: int
    blits: int
    barriers: int
    status: int
    parts: int


def read_trace(path):
    """Return CPU times and CP times in ns, still in their separate epochs."""
    rows = []
    dropped = 0
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("missing or partial NMPROF1 header")
        magic, hz, uptime, unix_ns = HEADER.unpack(raw)
        if magic != b"NMPROF1\0" or hz != 19_200_000:
            raise ValueError("expected NMPROF1 at 19.2 MHz")
        while raw := f.read(RECORD.size):
            if len(raw) != RECORD.size:
                raise ValueError("truncated record; copy the trace after normal exit")
            b = Batch(*RECORD.unpack(raw))
            if b.status == DROPPED:
                dropped += b.cb
                continue
            if (not b.cb or not b.parts or b.complete < b.commit or b.status > FAILED
                    or (b.submit and not b.commit <= b.submit <= b.complete)):
                raise ValueError(f"invalid CPU times or status for CB {b.cb}")
            if b.status == SAMPLED:
                if not b.submit or not b.start or b.start > b.end:
                    raise ValueError(f"invalid GPU samples for CB {b.cb}: {b.start}..{b.end}")
                b = b._replace(start=b.start * SECOND // hz, end=b.end * SECOND // hz)
            rows.append(b)
    if dropped:
        raise ValueError(f"{dropped} records dropped; phase totals would be incomplete")
    if not rows:
        raise ValueError("no completed command buffers")
    rows.sort(key=lambda b: (b.commit, b.cb, b.submit))
    for cb, group in groupby(rows, lambda b: b.cb):
        parts = list(group)
        if any(b.parts != len(parts) or b.complete != parts[0].complete for b in parts):
            raise ValueError(f"incomplete split CB {cb}")
    return rows, unix_ns - uptime


def read_phases(path, epoch):
    markers = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            seconds, name = line.split(maxsplit=1)
            start = int(Decimal(seconds) * SECOND) - epoch
        except (ValueError, InvalidOperation, OverflowError) as exc:
            raise ValueError(f"{path}:{n}: expected Unix seconds and a name") from exc
        if markers and start <= markers[-1][0]:
            raise ValueError(f"{path}:{n}: phase times must increase")
        markers.append((start, name))
    if not markers:
        raise ValueError("no phase markers")
    return markers


def phases(rows, markers):
    if markers:
        starts, names = zip(*markers)
        for index, group in groupby(rows, lambda b: bisect_right(starts, b.commit) - 1):
            yield names[index] if index >= 0 else "before first marker", list(group)
        return
    group, end, number = [], 0, 1
    for b in rows:
        if group and b.commit - end > SECOND:
            yield str(number), group
            group = []
            number += 1
        end = max(end, b.complete)
        group.append(b)
    yield str(number), group


def timing(samples):
    """Fit a shared offset, never assuming that uptime starts at CP tick zero."""
    # Each upload start <= CP begin + offset <= CP end + offset <= completion.
    # Allow one tick for the quantisation of the counter.
    lo = max(b.submit - b.start for b in samples) - 53
    hi = min(b.complete - b.end for b in samples) + 53
    if lo > hi:
        return None

    ordered = sorted(samples, key=lambda b: b.start)
    # A gap with work already submitted (e.g. on another queue) is not CPU starvation.
    # For each GPU start find the first upload among all work still to start.
    earliest = ordered[-1].submit
    upcoming = []
    for b in reversed(ordered):
        earliest = min(earliest, b.submit)
        upcoming.append(earliest)

    busy = gap = wait_lo = wait_hi = 0
    end = ordered[0].start
    tails = {}
    for b, upload in zip(ordered, reversed(upcoming)):
        if b.start > end:
            width = b.start - end
            gap += width
            wait_lo += min(width, max(0, upload - end - hi))
            wait_hi += min(width, max(0, upload - end - lo))
        busy += max(0, b.end - max(end, b.start))
        end = max(end, b.end)
        # Only the final GPU batch of each CB contributes to completion lag.
        tails[b.cb] = min(tails.get(b.cb, b.complete - b.end), b.complete - b.end)
    tail_lo = sum(max(0, t - hi) for t in tails.values()) / len(tails)
    tail_hi = sum(max(0, t - lo) for t in tails.values()) / len(tails)
    return busy, gap, wait_lo, wait_hi, tail_lo, tail_hi


def report(name, rows):
    wall = max(b.complete for b in rows) - rows[0].commit
    count = len({b.cb for b in rows})
    rate = f"{count * SECOND / wall:,.1f}" if wall else "n/a"
    print(f"Phase {name}: {wall / 1e6:.3f} ms wall | {count:,} commits | {rate} commits/s")
    counts = [sum(getattr(b, k) for b in rows) for k in ("dispatches", "draws", "blits", "barriers")]
    print("  {:,} dispatches, {:,} draws, {:,} blits, {:,} barriers".format(*counts))
    samples = [b for b in rows if b.status == SAMPLED]
    empty = sum(b.status == EMPTY for b in rows)
    missing = sum(b.status == MISSING for b in rows)
    failed = sum(b.status == FAILED for b in rows)
    print(f"  Batches: {len(samples):,} sampled, {empty:,} empty, {missing:,} missing, {failed:,} failed")
    if not samples or not wall:
        print("  GPU timing unavailable: no usable sample pairs")
        return
    result = timing(samples)
    if result is None:
        print("  GPU timing unavailable: CP and CPU clocks inconsistent within this phase")
        return
    busy, gap, wait_lo, wait_hi, tail_lo, tail_hi = result
    if missing or failed:
        print(f"  Partial coverage: sampled GPU busy {busy / 1e6:.3f} ms ({100 * busy / wall:.2f}%)"
              " | cannot attribute gaps")
        return
    print(f"  GPU busy {busy / 1e6:.3f} ms ({100 * busy / wall:.2f}%) | between batches {gap / 1e6:.3f} ms")
    print(f"  Waiting for CPU (pre-upload) {wait_lo / 1e6:.3f}–{wait_hi / 1e6:.3f} ms"
          f" | GPU end to completion (mean) {tail_lo / 1e3:.2f}–{tail_hi / 1e3:.2f} µs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--phases", type=Path, help="one 'Unix_seconds phase name' per line, in time order")
    args = parser.parse_args()
    try:
        rows, epoch = read_trace(args.trace)
        markers = read_phases(args.phases, epoch) if args.phases else []
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("NativeMetal level 1 • CP batch intervals, 19.2 MHz • pipelines not sampled")
    for name, group in phases(rows, markers):
        report(name, group)
    print("Busy = union of this process's batch intervals. Ranges reflect CPU/GPU clock alignment.")


if __name__ == "__main__":
    main()
