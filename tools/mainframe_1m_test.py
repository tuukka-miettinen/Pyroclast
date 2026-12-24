"""Exercise the manual 1M handover without systemd, a server or a GPU."""
from contextlib import ExitStack
import signal
import unittest
from unittest.mock import patch

import mainframe_1m as m


class Session(unittest.TestCase):
    def test_only_context_changes(self):
        args = ["serve", "--ctx", "524288", "--port", "8083,8082", "--tailscale", "on"]
        self.assertEqual(m.large_args(args), [*args[:2], "1048576", *args[3:]])
        self.assertEqual(args[2], "524288")
        for bad in (args[1:], args[:4], args + ["--ctx", "16384"], ["chat", *args[1:]],
                    args[:2] + ["1"] + args[3:], args[:4] + ["9000"]):
            with self.assertRaises(RuntimeError):
                m.large_args(bad)

    def test_busy_or_queued(self):
        empty = dict(active=0, running=0, decoding=0, paused=0, kv_reserved_tokens=0)
        for key in empty:
            with patch.object(m, "get", return_value={**empty, key: 1}):
                self.assertFalse(m.idle())
        for queued in (0, 1):
            with patch.object(m, "get", side_effect=[empty, dict(queued=queued)]):
                self.assertEqual(m.idle(), not queued)

    def setUp(self):
        s = ExitStack()
        self.addCleanup(s.close)
        self.events = []
        self.signals = {}
        s.enter_context(patch.object(m.signal, "signal", side_effect=self.signals.__setitem__))
        s.enter_context(patch.object(m.time, "sleep", return_value=None))
        s.enter_context(patch.object(m, "print", create=True))
        s.enter_context(patch.object(m.subprocess, "run",
                        side_effect=lambda argv, **_: self.events.append(argv[2])))
        self.launch = s.enter_context(patch.object(m.subprocess, "Popen"))
        self.child = self.launch.return_value
        self.child.poll.return_value = None
        self.child.terminate.side_effect = lambda: self.events.append("terminate")
        self.child.wait.side_effect = lambda **_: self.events.append("wait")
        self.ensure = s.enter_context(patch.object(m, "require_engine",
                                      side_effect=lambda pid: self.events.append(("only", pid))))
        self.startup = s.enter_context(patch.object(m, "wait_ready"))

    def test_interrupt_drains_and_restores(self):
        def boot(ctx, *_):
            if ctx == m.LARGE:
                self.signals[signal.SIGINT]()
            return True

        self.startup.side_effect = boot
        with patch.object(m, "idle", side_effect=[TimeoutError(), False, True]) as idle:
            m.session(["test"], {})
            self.assertEqual(idle.call_count, 3)
        self.assertEqual(self.events, ["stop", ("only", None), "terminate", "wait", ("only", None), "start"])
        self.startup.assert_called_with(m.NORMAL)

    def test_termination_before_model_start_restores(self):
        def terminate(pid):
            if self.ensure.call_count == 1:
                self.signals[signal.SIGTERM]()

        self.ensure.side_effect = terminate
        m.session(["test"], {})
        self.launch.assert_not_called()
        self.assertEqual(self.events, ["stop", "start"])
        self.startup.assert_called_once_with(m.NORMAL)

    def test_server_exit_while_waiting_for_stats_restores(self):
        def boot(ctx, *_):
            if ctx == m.LARGE:
                self.signals[signal.SIGHUP]()
            return True

        self.startup.side_effect = boot
        self.child.poll.side_effect = [None, 1, 1]
        with patch.object(m, "idle", side_effect=ConnectionError()), self.assertRaisesRegex(RuntimeError, "exited"):
            m.session(["test"], {})
        self.child.terminate.assert_not_called()
        self.assertEqual(self.events, ["stop", ("only", None), ("only", None), "start"])
        self.startup.assert_called_with(m.NORMAL)

    def test_failed_load_restores(self):
        self.startup.side_effect = [RuntimeError("load failed"), True]
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            m.session(["test"], {})
        self.assertEqual(self.events[-4:], ["terminate", "wait", ("only", None), "start"])
        self.startup.assert_called_with(m.NORMAL)

    def test_conflict_never_loads_second_engine(self):
        self.ensure.side_effect = RuntimeError("another engine")
        with self.assertRaisesRegex(RuntimeError, "another engine"):
            m.session(["test"], {})
        self.launch.assert_not_called()
        self.assertNotIn("start", self.events)


if __name__ == "__main__":
    unittest.main()
