"""Tests that Market Lab stays well under the SEC's request limits, even when the app runs
two pages at once, and backs off properly when the SEC says "too many requests"."""
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import sec_data


def submissions(dates, files=()):
    return {"filings": {"recent": {"form": ["8-K"] * len(dates), "items": ["2.02"] * len(dates),
                                   "filingDate": list(dates)}, "files": list(files)}}


class FakeSec:
    """Stand-in for `requests`: records when each URL was requested."""

    def __init__(self, status=200, slow=0.0):
        self.calls, self.status, self.slow, self.lock = [], status, slow, threading.Lock()

    def get(self, url, timeout=None, headers=None):
        with self.lock:
            self.calls.append((time.time(), url))
        time.sleep(self.slow)
        if "company_tickers" in url:
            payload = {str(i): {"cik_str": 100 + i, "ticker": f"T{i}", "title": ""} for i in range(6)}
        else:
            payload = submissions(["2025-02-01", "2025-05-01", "2025-08-01"])
        return types.SimpleNamespace(status_code=self.status, json=lambda: payload,
                                     text="Request Rate Threshold Exceeded" if self.status == 403 else "")


class PolitenessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.patches = [mock.patch.object(sec_data, "CACHE_DIR", root),
                        mock.patch.object(sec_data, "COOLDOWN_FILE", root / "cooldown_until.txt")]
        for p in self.patches:
            p.start()
        sec_data._memory.clear()
        sec_data.clear_warnings()
        sec_data.configure("Test Person test@example.com", demo=False)
        self.tickers = [f"T{i}" for i in range(6)]

    def tearDown(self):
        for p in self.patches:
            p.stop()
        sec_data._memory.clear()
        sec_data.configure("", demo=False)
        self.tmp.cleanup()

    def test_requests_are_spaced_out(self):
        fake = FakeSec()
        with mock.patch.dict(sys.modules, {"requests": fake}):
            sec_data.release_dates(self.tickers, "2025-01-01", "2025-12-31")
        times = [t for t, _ in fake.calls]
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertGreaterEqual(min(gaps), sec_data.MIN_SECONDS_BETWEEN_REQUESTS - 0.01)

    def test_two_page_runs_at_once_download_each_company_only_once(self):
        """What happened when switching strategies mid-download: now the second run waits and reuses."""
        fake = FakeSec(slow=0.02)
        with mock.patch.dict(sys.modules, {"requests": fake}), \
                mock.patch.object(sec_data, "MIN_SECONDS_BETWEEN_REQUESTS", 0.01):
            threads = [threading.Thread(target=sec_data.release_dates, args=(self.tickers, "2025-01-01", "2025-12-31"))
                       for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        company_calls = [u for _, u in fake.calls if "submissions" in u]
        self.assertEqual(len(company_calls), len(self.tickers))      # not 3x
        times = sorted(t for t, _ in fake.calls)
        self.assertTrue(all(b - a >= 0.009 for a, b in zip(times, times[1:])))   # never two at once

    def test_saved_dates_reused_and_older_history_only_when_needed(self):
        fake = FakeSec()
        with mock.patch.dict(sys.modules, {"requests": fake}), \
                mock.patch.object(sec_data, "MIN_SECONDS_BETWEEN_REQUESTS", 0.0):
            sec_data.release_dates(self.tickers, "2025-01-01", "2025-12-31")
            n = len(fake.calls)
            sec_data._memory.clear()                                    # a new app session
            sec_data.release_dates(self.tickers, "2025-03-01", "2025-12-31")
        self.assertEqual(len(fake.calls), n)                            # all from saved files

    def test_old_saves_with_a_recent_release_are_still_reused(self):
        cache = sec_data.CACHE_DIR / "releases" / "100.json"
        cache.parent.mkdir(parents=True)
        recent = (pd.Timestamp.today() - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
        cache.write_text(json.dumps({"dates": [recent], "covered_from": "2015-01-01"}))
        ten_days_ago = time.time() - 10 * 86400
        os.utime(cache, (ten_days_ago, ten_days_ago))                  # older than 7 days...
        fake = FakeSec()
        with mock.patch.dict(sys.modules, {"requests": fake}):
            dates = sec_data._releases_for(100, pd.Timestamp("2020-01-01"))
        self.assertEqual(dates, [recent])
        self.assertEqual(fake.calls, [])                                # ...but no new release is due yet

    def test_slow_down_message_pauses_everything_and_uses_saved_data(self):
        cache = sec_data.CACHE_DIR / "releases" / "100.json"
        cache.parent.mkdir(parents=True)
        cache.write_text(json.dumps({"dates": ["2024-01-01"], "covered_from": "2015-01-01"}))
        old = time.time() - 40 * 86400
        os.utime(cache, (old, old))                                     # stale: would normally refresh
        fake = FakeSec(status=403)
        with mock.patch.dict(sys.modules, {"requests": fake}), \
                mock.patch.object(sec_data, "MIN_SECONDS_BETWEEN_REQUESTS", 0.0):
            dates = sec_data._releases_for(100, pd.Timestamp("2020-01-01"))   # gets "slow down"
            self.assertEqual(dates, ["2024-01-01"])                     # falls back to saved
            self.assertTrue(sec_data.cooling_down())
            calls_after_block = len(fake.calls)
            sec_data._releases_for(100, pd.Timestamp("2020-01-01"))
            with self.assertRaises(sec_data.SecDataError):
                sec_data._releases_for(101, pd.Timestamp("2020-01-01"))  # nothing saved: clear error
        self.assertEqual(len(fake.calls), calls_after_block)           # no requests while paused
        self.assertTrue(any("slow down" in w for w in sec_data.warnings()))


if __name__ == "__main__":
    unittest.main()
