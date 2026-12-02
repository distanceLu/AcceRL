"""CPU regression for the transient /proc identity read during worker launch."""
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import parallel_eval as coordinator


class WorkerStartIdentityTests(unittest.TestCase):
    def setUp(self):
        self.child = Mock(pid=417)
        self.child.poll.return_value = None
        self.identity = {'pid':417, 'uid':1004, 'birth_ticks':42, 'state':'R'}
        self.probe = Mock(return_value=self.identity)
        self.environment = (coordinator.RUN_MARKER + '=ours').encode() + b'\0'

    def verify(self, *, remaining=60, signals=()):
        return coordinator.worker_start_identity(self.child, self.probe, 'ours', time.time()+remaining, signals)

    @patch.object(coordinator.time, 'sleep')
    def test_transient_identity_and_marker_reads_accept_same_child(self, sleep):
        self.probe.side_effect = [None, self.identity, self.identity, self.identity, self.identity]
        with patch.object(Path, 'read_bytes', side_effect=[b'', FileNotFoundError(), self.environment]):
            self.assertEqual(self.verify(), self.identity)
        self.assertEqual(sleep.call_count, 3)

    def test_rejects_marker_for_another_execution(self):
        with patch.object(Path, 'read_bytes', return_value=self.environment.replace(b'ours',b'other')), \
                self.assertRaisesRegex(RuntimeError, 'different execution marker'):
            self.verify()

    def test_same_birth_required_on_both_sides_of_marker_read(self):
        self.probe.side_effect = [self.identity, dict(self.identity, birth_ticks=43)]
        with patch.object(Path, 'read_bytes', return_value=self.environment), \
                self.assertRaisesRegex(RuntimeError, 'birth'):
            self.verify()

    def test_unproven_child_times_out_with_marker_reason(self):
        with patch.object(Path, 'read_bytes', return_value=b''), \
                self.assertRaisesRegex(RuntimeError, 'marker.*absent'):
            self.verify(remaining=30)

    def test_wrong_uid_and_exited_child_fail_immediately(self):
        self.probe.return_value = dict(self.identity, uid=999)
        with self.assertRaisesRegex(RuntimeError, 'UID'):
            self.verify()
        self.child.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, 'failed during startup'):
            self.verify()

    def test_respects_coordinator_interruption(self):
        with self.assertRaises(InterruptedError):
            self.verify(signals=[15])


if __name__ == '__main__':
    unittest.main()
