"""Offline checks for the coding replay, balanced worker sweep and context probe."""
import json
import unittest
from unittest.mock import patch

import bench_coder as coder
import bench_prefill
import bench_summary
import bench_workers
import context_test


def row(name, rnd, batch=None):
    item = dict(round=rnd, case=name, output_tokens=10, valid=True, wall_s=.151,
                prompt_s=.08, ttft_s=.097, decode_tps=100, cached_tokens=0, draft=10, accepted=8)
    if batch is not None:
        item["batch_s"] = batch
    return item


def sample():
    return dict(complete=True, rounds=2, extra_generated_tokens=0,
                requests=[row("pair", 1, .53), row("one", 1), row("pair", 1, .53),
                          row("one", 2), row("pair", 2, .2), row("pair", 2, .2)])


class Measurements(unittest.TestCase):
    def test_prefill_design(self):
        batches = list(bench_prefill.design(3))
        tags = [bench_prefill.body("marker", rep, n, size, i)["messages"][0]["content"].splitlines()[0]
                for rep, n, size in batches for i in range(n)]
        self.assertEqual(len(set(tags)), 90)
        self.assertCountEqual([(n, size) for _, n, size in batches],
                              [(n, size) for n in (1, 2, 4, 8) for size in (1, 4)] * 3)

    def test_prefill_wall_clock(self):
        before, after = dict(tokens_total=3, prefill_batches=0), dict(tokens_total=5, prefill_batches=1)
        rows = [dict(cache_n=0, prompt_n=1000, predicted_n=1, start=1.0, first=1.4, prompt_ms=390),
                dict(cache_n=0, prompt_n=1000, predicted_n=1, start=1.1, first=1.5, prompt_ms=390)]
        self.assertEqual(bench_prefill.measure(rows, before, after)["tps"], 4000)
        with self.assertRaises(ValueError):
            bench_prefill.measure(rows, before, dict(after, tokens_total=6))
        rows[0]["cache_n"] = 1
        with self.assertRaises(ValueError):
            bench_prefill.measure(rows, before, after)

    def test_worker_balance(self):
        self.assertEqual(len(bench_workers.LANGUAGES), 8)
        self.assertEqual(bench_workers.messages("hello"), [dict(role="user", content="hello")])
        self.assertEqual(bench_workers.messages("implement", "rust")[-1],
                         dict(role="assistant", content="```rust\n", prefix=True))
        for tasks in (bench_workers.TASKS, bench_workers.CODE_TASKS):
            self.assertEqual(len(tasks), 8)
        design = list(bench_workers.design())
        self.assertEqual(len(design), 64)
        for n in range(1, 9):
            chosen = [i for _, width, ids in design if width == n for i in ids]
            self.assertCountEqual(chosen, list(range(8)) * n)

    def test_short_worker_sweep(self):
        for bad in ("", "1,", "1,4,4", "0", "9", "2.5"):
            with self.assertRaises(ValueError):
                bench_workers.widths(bad)
        for choice in ("1", "8,1,4"):
            widths = bench_workers.widths(choice)
            jobs = list(bench_workers.design(widths))
            self.assertEqual(jobs, [x for x in bench_workers.design() if x[1] in widths])
            runs = [dict(workers=n, elapsed=2, completion_tokens=40*n,
                         requests=[dict(task=i, predicted_n=40, ttft=.4, predicted_per_second=25)
                                   for i in ids]) for _, n, ids in jobs]
            measured = bench_workers.summary(runs, widths)
            self.assertEqual(tuple(measured), widths)
            for n in widths:
                self.assertEqual(measured[n]["combined_tps"], 20*n)
            with self.assertRaises(ValueError):
                bench_workers.summary(runs[:-1], widths)
            with self.assertRaises(ValueError):
                bench_workers.summary(runs)

    def test_file_whitespace(self):
        text = json.loads(coder.read("a\n    b\nc\n", "hermes"))["content"]
        self.assertEqual(text, "1|a\n2|    b\n3|c")
        _, check = coder.edit("write", "test")

        def reply(content):
            call = coder.assistant("write_file", dict(path="mirror.py", content=content), 1)
            return {"calls": call["tool_calls"], "finish": "tool_calls"}

        self.assertTrue(check(reply(coder.MODULE)))
        self.assertTrue(check(reply(coder.MODULE.rstrip("\n"))))
        self.assertFalse(check(reply(coder.MODULE.replace("    return found", " return found"))))

    def test_concurrent_batches_count_once(self):
        result = bench_summary.coding(sample())
        self.assertEqual(result["wall_s"], [.681, .351])
        self.assertEqual(result["median_wall_s"], .516)
        self.assertEqual(result["cases"]["pair"]["batch_s"]["median"], .365)
        self.assertEqual(result["completion_tokens"], [30, 30])

    def test_incomplete_or_contaminated_run(self):
        for change in (lambda d: d.update(complete=False), lambda d: d["requests"].pop(),
                       lambda d: d.update(extra_generated_tokens=1),
                       lambda d: d["requests"][2].update(batch_s=4),
                       lambda d: d["requests"][0].pop("batch_s"),
                       lambda d: d["requests"][1].update(wall_s=0),
                       lambda d: d["requests"][0].update(output_tokens=-1)):
            data = sample()
            change(data)
            with self.assertRaises(ValueError):
                bench_summary.coding(data)

    def test_context_profiles(self):
        for arch, limit in (("nemochonk", 2400), ("deepseek", 14400), ("muse", 2400)):
            ready = dict(status="ok", arch=arch, max_ctx=131072)
            self.assertEqual(context_test.probe_timeout(ready, arch, None), limit)
            self.assertEqual(context_test.probe_timeout(ready, arch, 300), 300)
            if arch != "muse":
                self.assertEqual(context_test.probe_timeout(ready, None, None), limit)

    def test_context_refuses_unintended_work(self):
        ready = dict(status="ok", arch="muse", max_ctx=131072)
        for health, arch, seconds in ((ready, None, None), (ready, "deepseek", None),
                                      (ready, "muse", 0), (dict(ready, max_ctx=32768), "muse", None),
                                      (dict(ready, status="loading"), "muse", None),
                                      (dict(ready, arch="qwen4"), None, None)):
            with self.assertRaises(ValueError):
                context_test.probe_timeout(health, arch, seconds)

    def test_archive_sizing(self):
        def reject(client, prefix, padding, limit):
            tokens = prefix.count("\nrecord") * per_row + 230 + padding
            self.assertGreater(tokens, context - 64)
            msg = f"request ({tokens} tokens) exceeds the available context size ({context} tokens)"
            return 400, {"error": {"message": msg}}

        with patch.object(context_test, "post", reject):
            for context, per_row in ((65536, 14), (524288, 16), (1048576, 13)):
                prefix, padding, rows = context_test.size_input(None, context, [90800523, 67012225, 61234567], 1427)
                self.assertEqual(rows * per_row + 230 + padding, context - 64)
                self.assertLess(prefix.index("ORBIT"), prefix.index("LANTERN"))
                self.assertLess(prefix.index("LANTERN"), prefix.index("CEDAR"))


if __name__ == "__main__":
    unittest.main()
