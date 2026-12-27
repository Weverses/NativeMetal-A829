#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run directly for report tests, or pass tools/test-a829's front/test for capture tests."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import report as r

HOST = Path(sys.argv.pop()).resolve() if __name__ == "__main__" and len(sys.argv) == 2 else None
MS = 1_000_000


def batch(cb, commit, submit, start, end, complete, parts=1):
    return r.Batch(cb, commit * MS, submit * MS, start * MS, end * MS, complete * MS,
                   1, 0, 0, 1, r.SAMPLED, parts)


class Report(unittest.TestCase):
    def test_overlap_and_split(self):
        # The two clocks differ by 100 ms. Overlap counts once, and the hole
        # inside CB 1 is not GPU work. Only its last batch sets its lag.
        a = batch(1, 100, 101, 1, 3, 111, 2)
        b = batch(2, 101, 102, 2, 5, 105)
        c = batch(1, 100, 108, 9, 10, 111, 2)
        busy, gap, low, high, lag_low, lag_high = r.timing([c, a, b])
        self.assertEqual((busy, gap), (5 * MS, 4 * MS))
        self.assertLessEqual(low, 3 * MS)
        self.assertGreaterEqual(high, 3 * MS)
        self.assertLess(high - low, 110)
        self.assertAlmostEqual(lag_low, MS / 2, delta=60)
        self.assertAlmostEqual(lag_high, MS / 2, delta=60)

    def test_already_queued_and_clock_discontinuity(self):
        a = batch(1, 100, 101, 1, 3, 103)
        b = batch(2, 100, 102, 6, 7, 108)
        self.assertEqual(r.timing([a, b])[1:4], (3 * MS, 0, 0))
        self.assertIsNone(r.timing([a, b._replace(end=100 * MS)]))

    def test_phases_and_cli(self):
        rows = [batch(1, 100, 101, 1, 3, 103), batch(2, 1103, 1104, 1004, 1005, 1106),
                batch(3, 2107, 2108, 2008, 2009, 2110)]
        self.assertEqual([len(g) for _, g in r.phases(rows, [])], [2, 1])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace"
            marks = Path(d) / "phases"
            marks.write_text("# log\n1700000000.100 First phase\n1700000001.103 Second\n")
            with path.open("wb") as f:
                f.write(r.HEADER.pack(b"NMPROF1", 19200000, 0, 1700000000 * r.SECOND))
                for b in reversed(rows):
                    f.write(r.RECORD.pack(*b._replace(start=b.start * 12 // 625, end=b.end * 12 // 625)))
            self.assertEqual(r.read_trace(path)[0], rows)
            out = subprocess.check_output([sys.executable, r.__file__, path, "--phases", marks], text=True)
            self.assertIn("Phase First phase: 3.000 ms wall | 1 commits | 333.3 commits/s", out)
            self.assertIn("GPU busy 2.000 ms (66.67%)", out)
            self.assertIn("Phase Second: 1007.000 ms wall | 2 commits", out)
            with path.open("ab") as f:
                f.write(b"!")
            with self.assertRaisesRegex(ValueError, "truncated record"):
                r.read_trace(path)

    def test_reject_lost_or_partial_capture(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace"
            for row, reason in [(batch(1, 1, 2, 3, 4, 5, 2), "split"),
                                (batch(2, 1, 2, 3, 4, 5)._replace(status=r.DROPPED), "dropped")]:
                path.write_bytes(r.HEADER.pack(b"NMPROF1", 19200000, 0, 0) + r.RECORD.pack(*row))
                with self.assertRaisesRegex(ValueError, reason):
                    r.read_trace(path)


@unittest.skipUnless(HOST, "needs the mock front end")
class Capture(unittest.TestCase):
    def capture(self, case, enabled=True):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "capture"
            env = dict(os.environ, NM_V2_MOCK_DEVICE="a829", NMV2_OBJC_TEST_FILTER=case)
            if enabled:
                env["NM_PROFILE"] = str(path)
            else:
                env.pop("NM_PROFILE", None)
            p = subprocess.run([HOST], cwd=d, env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            if not enabled:
                self.assertFalse(path.exists())
                return
            rows, _ = r.read_trace(path)
            # Mock transport retires a NOP. Never invent timestamps from the host.
            self.assertTrue(all(not b.start and not b.end and b.status != r.SAMPLED for b in rows))
            return rows

    def test_batches_and_disabled_path(self):
        self.capture("r14_batched_indexed", enabled=False)
        rows = self.capture("r14_batched_indexed")
        self.assertEqual(rows[0].draws, 70)
        self.assertEqual([b.parts for b in rows if b.cb == 3], [2, 2])
        self.assertEqual(self.capture("device_buffer_and_empty")[0].status, r.EMPTY)
        self.assertEqual(self.capture("failed_command_buffer_signals_events")[0].status, r.FAILED)

    def test_counts_and_flush_on_exit(self):
        rows = self.capture("r13_compute_bindless")
        self.assertEqual([b.dispatches for b in rows], [10, 3, 1])
        self.assertTrue(all(b.status == r.MISSING and b.submit for b in rows))
        b, = self.capture("tiled_subrect_texture_copy")
        self.assertEqual((b.blits, b.barriers), (2, 1))


if __name__ == "__main__":
    unittest.main()
