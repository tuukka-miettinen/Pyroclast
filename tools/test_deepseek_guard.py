"""Exercise the thermal guard with temporary sensor files and a CPU-only child."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import deepseek_guard as guard


class GuardTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        hw = self.root / "card0/device/hwmon/hwmon3"
        hw.mkdir(parents=True)
        (hw / "name").write_text("amdgpu")
        for i, label in enumerate(["edge", "junction", "mem"], 1):
            (hw / f"temp{i}_label").write_text(label)
            (hw / f"temp{i}_input").write_text(str((i+4)*10000))
        self.sensors = guard.sensors(self.root)

    def child(self, code, pace=guard.PACE):
        report = self.root / "summary.json"
        with contextlib.redirect_stderr(io.StringIO()):
            status = guard.run([sys.executable, "-c", code], self.sensors, report, pace)
        return status, json.loads(report.read_text())

    def test_normal_exit(self):
        status, r = self.child(f"import os; assert os.environ['PYROCLAST_HOTSPOT_C'] == '{guard.PACE}'")
        self.assertEqual(status, 0)
        self.assertIsNone(r["error"])
        self.assertEqual(r["peak_c"], dict(edge=50, junction=60, mem=70))

    def test_hot_before_start(self):
        self.sensors["junction"].write_text(str(1000 * guard.CUTOFF))
        status, r = self.child("raise AssertionError()")
        self.assertEqual(status, 2)
        self.assertIsNone(r["child_status"])
        self.assertIn("cutoff", r["error"])

    def test_lower_target_preserves_cutoff(self):
        status, r = self.child("import os; assert os.environ['PYROCLAST_HOTSPOT_C'] == '74'", 74)
        self.assertEqual((status, r["target_c"], r["cutoff_c"]), (0, 74, 90))

    def test_raise_target_refused(self):
        with self.assertRaises(ValueError):
            self.child("raise AssertionError()", guard.PACE + 1)

    def test_child_error(self):
        status, r = self.child("raise SystemExit(7)")
        self.assertEqual((status, r["child_status"]), (7, 7))
        self.assertIsNone(r["error"])

    @unittest.skipUnless(sys.platform == "linux", "Linux parent-death signal")
    def test_guard_lost(self):
        # A separate guard disappears without cleanup. Its child would
        # otherwise outlive it and write the second marker.
        started = self.root / "ready"
        orphan = self.root / "orphan"
        code = (f"import time, pathlib; pathlib.Path({str(started)!r}).touch(); "
                f"time.sleep(1); pathlib.Path({str(orphan)!r}).touch()")
        outer = ("import os, sys, time, deepseek_guard as g\n"
                 f"p = g.launch([sys.executable, '-c', {code!r}], os.environ)\n"
                 f"while not os.path.exists({str(started)!r}) and p.poll() is None: time.sleep(.01)\n"
                 "os._exit(0)")
        subprocess.run([sys.executable, "-B", "-c", outer], check=True,
                       cwd=Path(__file__).parent, timeout=5)
        self.assertTrue(started.exists())
        time.sleep(1.1)
        self.assertFalse(orphan.exists())

    def test_hot_after_start(self):
        sensor = str(self.sensors["mem"])
        status, r = self.child(f"import time; open({sensor!r},'w').write('91000'); time.sleep(3)")
        self.assertEqual(status, 2)
        self.assertLess(r["child_status"], 0)
        self.assertEqual(r["peak_c"]["mem"], 91)

    def test_missing_sensor(self):
        sensor = str(self.sensors["edge"])
        status, r = self.child(f"import time,os; os.unlink({sensor!r}); time.sleep(3)")
        self.assertEqual(status, 2)
        self.assertLess(r["child_status"], 0)
        self.assertIsNotNone(r["error"])

    def test_corrupt_reading(self):
        self.sensors["edge"].write_text("0")
        with self.assertRaises(ValueError):
            guard.read(self.sensors)
        self.sensors["mem"].with_name("temp3_label").unlink()
        with self.assertRaises(RuntimeError):
            guard.sensors(self.root)


if __name__ == "__main__":
    unittest.main()
