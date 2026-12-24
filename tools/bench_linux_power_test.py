"""Sensor checks without an AMD GPU, API connection or model."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench_linux_power as power


class Monitor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.gpu = Path(tmp.name) / "card5/device"
        self.hw = self.gpu / "hwmon/hwmon8"
        self.hw.mkdir(parents=True)
        for key, value in [("name", "amdgpu"), ("temp1_label", "mem"), ("temp1_input", "76500"),
                           ("temp3_label", "junction"), ("temp3_input", "82500"),
                           ("power1_average", "202750000"), ("fan1_input", "1450")]:
            (self.hw / key).write_text(value + "\n")

    def test_snapshot_without_server(self):
        with patch("sys.argv", ["power", "--observe", "--card", "card5"]), \
                patch.object(power, "gpu_path", return_value=self.gpu) as gpu, \
                patch.object(power.bench, "Client") as client, patch("sys.stdout", new_callable=io.StringIO) as out:
            power.main()
            client.assert_not_called()
            gpu.assert_called_once_with("card5")
            result = json.loads(out.getvalue())
        self.assertEqual(result["card"], "card5")
        self.assertNotIn("window", result)
        row = result["latest"]
        self.assertEqual((row["junction_C"], row["mem_C"]), (82.5, 76.5))
        self.assertEqual((row["gpu_W"], row["fan_rpm"]), (202.75, 1450))
        self.assertIsNone(row["gpu_busy_pct"])

    def test_time_window(self):
        now = 0

        def delay(seconds):
            nonlocal now
            now += seconds

        with patch.object(power.time, "monotonic", side_effect=lambda: now), \
                patch.object(power.time, "sleep", side_effect=delay):
            result = power.observe(self.gpu, self.hw, 2)
        self.assertEqual(result["seconds"], 2)
        self.assertEqual(result["window"]["samples"], 9)
        self.assertEqual(result["window"]["junction_C"]["p95"], 82.5)

    def test_missing_values_and_peak(self):
        rows = [{}, {"junction_C": None}] + [{"junction_C": i} for i in range(1, 21)]
        self.assertEqual(power.summarize(rows, detailed=True)["junction_C"],
                         dict(median=10.5, p95=19, max=20, n=20))
        self.assertEqual(power.summarize(rows), dict(samples=22, junction_C=dict(median=10.5, max=20)))
        self.assertEqual(power.summarize([]), dict(samples=0))

    def test_invalid_modes(self):
        for args in (["--observe", "-1"], ["--observe", "--rounds", "1"]):
            with patch("sys.argv", ["power", *args]), patch("sys.stderr"), self.assertRaises(SystemExit):
                power.main()


if __name__ == "__main__":
    unittest.main()
