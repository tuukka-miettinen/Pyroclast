"""Fixture and validation checks for the agent turn replay. No server needed."""
from unittest import TestCase, main
from unittest.mock import patch
import json

import bench_turns as b


def call(name, args):
    return {"finish": "tool_calls", "calls": [{"function": {
        "name": name, "arguments": json.dumps(args)}}]}


class Turns(TestCase):
    def test_round_time_and_accounting(self):
        row = dict(valid=True, read_tokens=7, cached_tokens=93, prompt_tokens=100,
                   output_tokens=20, decode_tokens=20, wall_s=1.5)
        groups = [dict(round=i, label="shared", requests=[row]*4, elapsed=t)
                  for i, t in enumerate([2, 4, 3], 1)]
        result = b.summary(groups, 3, False)
        self.assertEqual((result["requests"], result["passed"]), (12, 12))
        self.assertEqual((result["wall_s"], result["median_round_s"]), (9, 3))
        self.assertEqual((result["read_tokens"], result["output_tokens"]), (84, 240))
        with self.assertRaises(ValueError):
            b.summary(groups, 4, False)
        for key in ("read_tokens", "output_tokens"):
            bad = dict(row, **{key: 10})
            with self.assertRaises(ValueError):
                b.totals([dict(groups[0], requests=[bad])])
        for seconds in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                b.totals([dict(groups[0], elapsed=seconds)])

    def test_archive_totals_separate_the_initial_read(self):
        row = dict(valid=True, read_tokens=7, cached_tokens=93, prompt_tokens=100,
                   output_tokens=20, decode_tokens=20)
        groups = [dict(round=int(k != "load"), label="pi.archive.0." + k, requests=[row], elapsed=t)
                  for k, t in [("load", 12), ("tool", 1), ("copy", 3), ("code", 2)]]
        result = b.summary(groups, 1, True)
        self.assertEqual(result["wall_s"], 18)
        self.assertEqual(result["revisions"]["wall_s"], 6)
        self.assertEqual(result["revisions"]["read_tokens"], 21)
        self.assertEqual(result["code"]["wall_s"], 2)

    def test_sizes_and_shapes(self):
        self.assertEqual([x["function"]["name"] for x in b.PI], ["read", "bash", "edit", "write"])
        self.assertEqual(len(b.PI), 4)
        for t, expected in zip(b.PI, (711, 565, 1219, 453)):
            self.assertLess(abs(len(json.dumps(t)) / expected - 1), 0.1)
        self.assertLess(abs(len(b.SYSTEM) / 2502 - 1), 0.1)
        required = b.PI[2]["function"]["parameters"]["properties"]["edits"]["items"]["required"]
        self.assertEqual(required, ["oldText", "newText"])

    def test_inspect(self):
        for agent, name in (("pi", "read"), ("hermes", "read_file")):
            body, check = b.inspect(agent, "Z", "events.rs", "medium")
            self.assertEqual(body["reasoning_effort"], "medium")
            self.assertTrue(check(call(name, {"path": "events.rs"})))
            self.assertFalse(check(call(name, {"path": "src/events.rs"})))
            self.assertFalse(check(call(name, {"path": "events.rs", "limit": 1})))

    def test_edits(self):
        for agent in b.AGENTS:
            steps = list(b.edits(agent, "Z"))
            last, (report, check) = steps[-1]
            self.assertEqual(last, "report")
            self.assertTrue(check({"text": "31\n", "finish": "stop", "calls": []}))
            for i, (name, (body, verify)) in enumerate(steps[:-1]):
                self.assertEqual(len(body["messages"]), 2*i + 2)
                self.assertEqual(report["messages"][:2*i+2], body["messages"])
                reply = report["messages"][2*i+2]
                args = json.loads(reply["tool_calls"][0]["function"]["arguments"])
                self.assertTrue(verify(call(name, args)))
                self.assertFalse(verify(call(name, {})))
                self.assertFalse(verify(call("another", args)))

    def test_file_text(self):
        for agent in b.AGENTS:
            body, check = b.file_edit(agent, "Z", True)
            method = body["tool_choice"]["function"]["name"]
            self.assertTrue(check(call(method, {"path": "mirror.py", "content": b.MODULE})))
            self.assertFalse(check(call(method, {"path": "mirror.py", "content": b.MODULE.rstrip()})))
            self.assertFalse(check(call(method, {"path": "mirror.py", "content": b.MODULE.replace("    ", " ")})))
            _, check = b.file_edit(agent, "Z", False)
            before = b.MODULE[b.MODULE.index("def hourly("):b.MODULE.index("def export(")].rstrip()
            after = before.replace("sum(readings) / len(readings)", "round(sum(readings) / len(readings), 2)")
            self.assertNotEqual(before, after)
            if agent == "pi":
                self.assertTrue(check(call("edit", {"path": "sensors.py", "edits": [{"oldText": before, "newText": after}]})))
            else:
                self.assertTrue(check(call("patch", {"path": "sensors.py", "old_string": before, "new_string": after})))

    def test_histories(self):
        for agent in b.AGENTS:
            steps = list(b.followups(agent, "Z", 20))
            self.assertEqual(len(steps), 6)
            for i, (_, (body, check)) in enumerate(steps[1:]):
                answer = {"text": str(50091 + i * 19), "finish": "stop", "calls": []}
                self.assertTrue(check(answer))
                self.assertFalse(check(dict(answer, finish="length")))
                self.assertFalse(check(dict(answer, text="0")))
                self.assertFalse(check(dict(answer, calls=[{}])))
                self.assertEqual(steps[i][1][0]["messages"], body["messages"][:-3])
                self.assertIn("max_completion_tokens" if agent == "pi" else "max_tokens", body)

    def test_large_archive(self):
        for agent, blocks in (("pi", 6000), ("hermes", 3800)):
            steps = list(b.archive(agent, "Z", 1, large=True))
            self.assertEqual(len(steps), 8)
            first = steps[0][2][0]["messages"][:-1]
            second = steps[4][2][0]["messages"][:-1]
            self.assertEqual(first, second[:len(first)])
            for stage, prefix in enumerate((first, second)):
                text = prefix[-2]["content"]
                if agent == "hermes":
                    text = json.loads(text)["content"]
                self.assertEqual(text.count("def reader_"), blocks)
                self.assertIn(f"def reader_{'AB'[stage]}_{blocks-1}", text)
                for label, _, (body, _) in steps[stage*4:stage*4+4]:
                    self.assertTrue(label.startswith(f"{agent}.archive.{stage}."))
                    self.assertEqual(body["messages"][:len(prefix)], prefix)

    def test_refuse_large_archive_without_large_context(self):
        argv = ["bench_turns.py", "--out", "never-written.json", "--settings", "test",
                "--cases", "archive", "--archive-1m", "hermes"]
        with patch("sys.argv", argv), patch.object(b, "Client") as client, patch("sys.stderr"):
            client.return_value.get.side_effect = [
                dict(arch="nemochonk", status="ok", max_ctx=524288), {}, {}]
            with self.assertRaises(SystemExit) as exc:
                b.main()
            self.assertEqual(exc.exception.code, 2)
            client.return_value.stream.assert_not_called()

    def test_archive_branches(self):
        for agent, levels in (("pi", 5), ("hermes", 4)):
            previous = []
            turns = iter(b.archive(agent, "JUNIPER", 2))
            for idx in range(levels):
                label, rep, (body, check) = next(turns)
                self.assertEqual((label, rep), (f"{agent}.archive.{idx}.load", 0))
                self.assertTrue(check(dict(finish="stop", text="Ready.")))
                prefix = body["messages"][:-1]
                self.assertEqual(prefix[:len(previous)], previous)
                self.assertGreater(len(prefix), len(previous))
                previous = prefix
                for n in (1, 2):
                    for kind in ("tool", "code", "copy"):
                        label, rep, (body, check) = next(turns)
                        self.assertEqual((label, rep), (f"{agent}.archive.{idx}.{kind}", n))
                        self.assertEqual(body["messages"][:len(prefix)], prefix)
                        if kind == "tool":
                            code = 40050 + n*81 + idx
                            self.assertTrue(check(dict(text=str(code), calls=[], finish="stop")))
                            self.assertFalse(check(dict(text="0", calls=[], finish="stop")))
                        if kind == "code":
                            self.assertTrue(check(dict(text="import sqlite3\ndef scan():", finish="length", calls=[])))
                            self.assertFalse(check(dict(text="", finish="length", calls=[])))
                        if kind == "copy":
                            name = body["tool_choice"]["function"]["name"]
                            self.assertTrue(check(call(name, {"path": "mirror.py", "content": b.MODULE})))
            self.assertIsNone(next(turns, None))


if __name__ == "__main__":
    main()
