#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Report NativeMetal batch and serialized compute timing (standard library only)."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path
import re
import struct
from typing import NamedTuple

HEADER = struct.Struct("<8sQQQ")
RECORD = struct.Struct("<6Q6I")
FRAME = struct.Struct("<II")
PIPELINE = struct.Struct("<Q16I")
DISPATCH = struct.Struct("<3Q8I")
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


class Dispatch(NamedTuple):
    pipeline: int
    start: int
    end: int
    grid: tuple
    group: tuple
    indirect: bool


class Capture(NamedTuple):
    rows: list
    epoch: int
    exact: bool
    pipelines: dict
    dispatches: dict


def frames(f, exact):
    while raw := f.read(FRAME.size if exact else RECORD.size):
        if not exact:
            if len(raw) != RECORD.size:
                raise ValueError("truncated record; copy the trace after normal exit")
            yield 1, raw
            continue
        if len(raw) != FRAME.size:
            raise ValueError("truncated frame header")
        kind, length = FRAME.unpack(raw)
        if kind not in (1, 2) or not RECORD.size <= length <= 4 * 1024 * 1024:
            raise ValueError(f"invalid frame kind {kind} or length {length}")
        data = f.read(length)
        if len(data) != length:
            raise ValueError("truncated frame payload")
        yield kind, data


def decode_steps(b, data, pipelines):
    if len(data) % DISPATCH.size or (b.status != FAILED and len(data) != b.dispatches * DISPATCH.size):
        raise ValueError(f"dispatch count mismatch for CB {b.cb}")
    previous = b.start
    for pid, start, end, x, y, z, tx, ty, tz, indirect, reserved in DISPATCH.iter_unpack(data):
        if pid not in pipelines or not (tx and ty and tz) or indirect > 1 or reserved:
            raise ValueError(f"invalid pipeline or geometry for CB {b.cb}")
        if b.status == SAMPLED and (start or end):
            if not previous <= start <= end <= b.end:
                raise ValueError(f"dispatch outside batch or out of order for CB {b.cb}")
            previous = end
        elif start or end:
            raise ValueError(f"unretired dispatch samples for CB {b.cb}")
        grid = (x * tx, y * ty, z * tz) if indirect else (x, y, z)
        yield Dispatch(pid, start, end, grid, (tx, ty, tz), bool(indirect))


def read_profile(path):
    """Batch times in ns; dispatch samples keep raw 19.2 MHz ticks."""
    rows = []
    pipelines = {}
    steps = defaultdict(list)
    split_steps = defaultdict(list)
    dropped = 0
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("missing or partial profile header")
        magic, hz, uptime, unix_ns = HEADER.unpack(raw)
        if magic not in (b"NMPROF1\0", b"NMPROF2\0") or hz != 19_200_000:
            raise ValueError("expected NMPROF1 or NMPROF2 at 19.2 MHz")
        exact = magic == b"NMPROF2\0"
        for kind, data in frames(f, exact):
            if kind == 2:
                pid, *facts = PIPELINE.unpack_from(data)
                name = data[PIPELINE.size:].decode("utf-8")
                if not name or not pid or pid in pipelines:
                    raise ValueError(f"invalid or duplicate pipeline {pid}")
                pipelines[pid] = (name, facts)
                continue
            b = Batch(*RECORD.unpack_from(data))
            if b.status == DROPPED:
                dropped += b.cb
                continue
            if (not b.cb or not b.parts or b.complete < b.commit or b.status > FAILED
                    or (b.submit and not b.commit <= b.submit <= b.complete)):
                raise ValueError(f"invalid CPU times or status for CB {b.cb}")
            if exact and (b.dispatches or len(data) > RECORD.size):
                decoded = decode_steps(b, memoryview(data)[RECORD.size:], pipelines)
                if b.parts > 1:
                    # The writer retires split batches newest first. Keep untimed
                    # dispatches in their own batch, even when their ticks are zero.
                    split_steps[b.cb].append((b.submit, b.start, list(decoded)))
                else:
                    steps[b.cb].extend(decoded)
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
    for cb, segments in split_steps.items():
        for _, _, part in sorted(segments, key=lambda s: s[:2]):
            steps[cb].extend(part)
    return Capture(rows, unix_ns - uptime, exact, pipelines, steps)


def read_trace(path):
    """Return CPU times and CP times in ns, still in their separate epochs."""
    capture = read_profile(path)
    return capture.rows, capture.epoch


def read_phases(path, epoch):
    markers = []
    lines = path.read_text(errors="replace").splitlines()
    # A timestamped program log uses the same CLOCK_UPTIME_RAW as the driver.
    running = re.compile(r"^\[\s*(\d+(?:\.\d+)?)\]\s+Running\s+(.+?)\s*$")
    log = any(running.match(line) for line in lines)
    for n, line in enumerate(lines, 1):
        if log:
            match = running.match(line)
            if not match:
                continue
            seconds, name = match.groups()
            start = int(Decimal(seconds) * SECOND)
        else:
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
    noun = "commit" if count == 1 else "commits"
    print(f"Phase {name}: {wall / 1e6:.3f} ms wall | {count:,} {noun} | {rate} commits/s")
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


def shape(dims):
    return "×".join(map(str, dims))


def report_pipelines(rows, capture):
    totals = defaultdict(int)
    shapes = defaultdict(dict)
    missing = 0
    for cb in {b.cb for b in rows}:
        for d in capture.dispatches.get(cb, ()):
            if not d.start or not d.end:
                missing += 1
                continue
            ticks = d.end - d.start
            totals[d.pipeline] += ticks
            key = (d.grid, d.group, d.indirect)
            times = shapes[d.pipeline].setdefault(key, [0, 0])
            times[0] += ticks
            times[1] += 1
    total = sum(totals.values())
    if not totals:
        print(f"  Serialized compute: {missing} untimed dispatches" if missing else "  No compute dispatches")
        return
    print(f"  Serialized compute: {total / 19200:.3f} ms | {missing} untimed dispatches")
    if not total:
        return
    print("  Top pipelines by share of timed dispatches (grid in threads; tg = threads per group)")
    for pid, ticks in sorted(totals.items(), key=lambda p: (-p[1], p[0]))[:20]:
        name, facts = capture.pipelines[pid]
        calls = sum(n for _, n in shapes[pid].values())
        print(f"  {100 * ticks / total:6.2f}%  {ticks / 19200:10.3f} ms  {calls:7,} calls"
              f"  {ticks / 19.2 / calls:9.3f} µs/call  p{pid:06} {name}")
        if facts[0]:
            ins, full, half, waves, spill, const, isam, isam_v, ldib, ldg, ldl, stl, stib, stg, sy, ss = facts
            print(f"           instr {ins}  regs full/half {full}/{half}  max waves {waves}"
                  f"  spill {spill} B  const {const} vec4")
            print(f"           isam {isam}  isam.v {isam_v}  ldib {ldib}  ldg {ldg}  ldl/stl {ldl}/{stl}"
                  f"  stib/stg {stib}/{stg}  (sy) {sy}  (ss) {ss}")
        else:
            print("           compiler facts unavailable")
        for (grid, group, indirect), (duration, n) in sorted(shapes[pid].items(), key=lambda x: -x[1][0]):
            kind = " indirect" if indirect else ""
            print(f"           grid {shape(grid)}  tg {shape(group)}{kind}  {n:,} × {duration / 19.2 / n:.3f} µs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--phases", type=Path, help="Unix_seconds name list or [uptime_seconds] Running name log")
    args = parser.parse_args()
    try:
        capture = read_profile(args.trace)
        markers = read_phases(args.phases, capture.epoch) if args.phases else []
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if capture.exact:
        print("NativeMetal level 2 • serialized dispatches • timings include idle waits; not normal throughput")
    else:
        print("NativeMetal level 1 • CP batch intervals, 19.2 MHz • pipelines not sampled")
    for name, group in phases(capture.rows, markers):
        report(name, group)
        if capture.exact:
            report_pipelines(group, capture)
    print("Busy = union of this process's batch intervals. Ranges reflect CPU/GPU clock alignment.")


if __name__ == "__main__":
    main()
