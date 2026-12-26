"""Exercise standard benchmark pacing without a GPU or a running server."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench


class BenchmarkPause(unittest.TestCase):
    def run_sample(self, args):
        events = []
        response = dict(timings=None, usage=None, total_s=0.25, ttft_s=None,
                        first_answer_s=None, finish="stop", error=None,
                        calls=[], think="", text="OK")
        with tempfile.TemporaryDirectory() as directory:
            argv = ["bench", "--rounds", "1", "--skip-sanity", "--out", directory, *args]
            with patch("sys.argv", argv), patch("sys.stdout", new_callable=io.StringIO), \
                    patch.object(bench.time, "sleep", side_effect=events.append), \
                    patch.object(bench, "Client") as client:
                client.return_value.get.side_effect = [
                    dict(engine="pyroclast", status="ok", max_ctx=524288), {"data": []}
                ]

                def stream(_body):
                    events.append("request")
                    return response

                client.return_value.stream.side_effect = stream
                self.assertEqual(bench.main(), 0)
            report, = Path(directory).glob("*/results.json")
            data = json.loads(report.read_text())
            self.assertEqual(data["run"]["duration_s"], 1.0)
            return events, data["configuration"], report.with_name("README.md").read_text()

    def test_default_is_unpaced(self):
        events, config, readme = self.run_sample([])
        self.assertEqual(events, ["request"] * 4)
        self.assertNotIn("pause_seconds", config)
        self.assertNotIn("pauses", readme)

    def test_pause_between_requests_only(self):
        events, config, readme = self.run_sample(["--pause-seconds", "4"])
        self.assertEqual(events, ["request", 4] * 3 + ["request"])
        self.assertEqual(config["pause_seconds"], 4)
        self.assertIn("4 seconds", readme)

    def test_negative_pause_rejected_before_connection(self):
        with patch("sys.argv", ["bench", "--pause-seconds", "-1"]), \
                patch("sys.stderr"), patch.object(bench, "Client") as client:
            with self.assertRaises(SystemExit) as exc:
                bench.main()
            self.assertEqual(exc.exception.code, 2)
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
