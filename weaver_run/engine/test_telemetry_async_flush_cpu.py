"""CPU-only tests for non-blocking Telemetry queueing and lock-decoupled SQLite flushes."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from telemetry import ReplayLedger, Telemetry


class TelemetryAsyncFlushTests(unittest.TestCase):
    def test_queue_does_not_block_while_io_lock_is_contended(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "telemetry.sqlite")
            writer = Telemetry("policy_replay", "replay-0", db_path=db_path, run_id="r1",
                               flush_records=64, flush_seconds=60.0)
            ledger = ReplayLedger(writer, "policy", 1000)
            try:
                io_held = threading.Event()
                release_io = threading.Event()

                def hold_io():
                    with writer._io_lock:
                        io_held.set()
                        release_io.wait(timeout=5.0)

                holder = threading.Thread(target=hold_io)
                holder.start()
                self.assertTrue(io_held.wait(timeout=2.0))

                started = time.perf_counter()
                for i in range(200):
                    ledger.add(f"s-{i}", episode_id=f"ep-{i // 10}", sample_index=i % 10,
                               model_versions={"policy": 1})
                    writer.event("fresh_segment_added", actual_batch=1, details={"i": i})
                for i in range(50):
                    ledger.evict(f"s-{i}", "fresh_capacity")
                elapsed = time.perf_counter() - started
                self.assertLess(elapsed, 0.25, "Queueing blocked on held SQLite I/O lock")

                release_io.set()
                holder.join(timeout=2.0)
                writer.flush()
            finally:
                writer.close()

            with closing(sqlite3.connect(db_path)) as conn:
                events = conn.execute("SELECT COUNT(*) FROM events WHERE kind='fresh_segment_added'").fetchone()[0]
                total, resident, evicted = conn.execute(
                    "SELECT COUNT(*), SUM(resident), SUM(eviction_reason='fresh_capacity') FROM replay_samples"
                ).fetchone()
            self.assertEqual(events, 200)
            self.assertEqual((total, resident, evicted), (200, 150, 50))

    def test_failed_flush_preserves_pending_records_for_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "telemetry.sqlite")
            writer = Telemetry("driver", "d0", db_path=db_path, run_id="r2",
                               flush_records=1000, flush_seconds=60.0)
            try:
                writer.event("step_a", details={"seq": 1})
                writer.event("step_b", details={"seq": 2})

                class FailingConnection:
                    def __init__(self, real):
                        self.real = real
                        self.rolled_back = False

                    def execute(self, sql, *args):
                        if sql == "BEGIN IMMEDIATE":
                            raise sqlite3.OperationalError("database is locked")
                        return self.real.execute(sql, *args)

                    def rollback(self):
                        self.rolled_back = True

                real_conn = writer.connection
                failing = FailingConnection(real_conn)
                writer.connection = failing
                with self.assertRaises(sqlite3.OperationalError):
                    writer.flush()
                self.assertTrue(failing.rolled_back)
                writer.connection = real_conn
                writer.event("step_c", details={"seq": 3})
                writer.flush()
            finally:
                writer.close()

            with closing(sqlite3.connect(db_path)) as conn:
                kinds = [r[0] for r in conn.execute("SELECT kind FROM events ORDER BY id").fetchall()]
            self.assertEqual(kinds, ["step_a", "step_b", "step_c"])

    def test_close_drains_all_pending_and_stops_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "telemetry.sqlite")
            writer = Telemetry("worker", "w0", db_path=db_path, run_id="r3",
                               flush_records=128, flush_seconds=60.0)
            for i in range(400):
                writer.event("tick", details={"i": i})
            writer.close()
            self.assertFalse(writer._thread.is_alive())
            with closing(sqlite3.connect(db_path)) as conn:
                count = conn.execute("SELECT COUNT(*) FROM events WHERE kind='tick'").fetchone()[0]
            self.assertEqual(count, 400)


if __name__ == "__main__":
    unittest.main()
