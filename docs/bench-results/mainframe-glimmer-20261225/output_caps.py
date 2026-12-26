"""Replay synthetic coding and tool-history prompts. Never execute code or tools."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from bench import Client, rates
from bench_coder import history, new_code


def inspect(answer):
    text = answer["text"]
    calls = [c["function"] for c in answer["calls"]]
    blocks = re.findall(r"^~~~(?:py|python)?\s*\n(.*?)^~~~", text.replace(chr(96) * 3, "~~~"),
                        flags=re.DOTALL | re.MULTILINE | re.IGNORECASE)
    valid = 0
    tests = 0
    for code in blocks or [text]:
        try:
            tree = ast.parse(code)
        except (ValueError, SyntaxError):
            continue
        valid += 1
        tests += sum(isinstance(x, ast.FunctionDef) and x.name.startswith("test") for x in ast.walk(tree))
    digest = hashlib.sha256(json.dumps([text, answer["think"], calls]).encode()).hexdigest()
    return dict(characters=len(text), reason_characters=len(answer["think"]), calls=len(calls),
                first_def=text.find("def "), first_class=text.find("class "), code_blocks=len(blocks),
                parseable=valid, test_functions=tests, finish=answer["finish"], digest=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    parser.add_argument("--settings", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    client = Client(args.base)
    health = client.get("/health")
    if health["arch"] != "muse" or health["status"] != "ok" or client.get("/status")["busy"]:
        raise SystemExit("Expected an idle Glimmer server")
    args.out.touch(exist_ok=False)
    report = dict(settings=args.settings, version=health["version"], context=health["max_ctx"], requests=[])
    for case, marker in (("python", "mainframe-glimmer-1-python"), ("quad-python", "mainframe-glimmer-1-quad3")):
        prefix = None
        for limit in (320, 768, 3072):
            body, check = new_code("python", marker)
            body["max_tokens"] = limit
            reply = client.stream(body)
            if reply["error"] or not reply["timings"] or not reply["usage"]:
                raise RuntimeError("Bad response")
            if prefix is None:
                prefix = reply["text"]
            row = dict(case=case, limit=limit, **rates(reply), **inspect(reply), starts_the_same=reply["text"].startswith(prefix),
                       original_predicate=check(reply), total_s=reply["total_s"])
            report["requests"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(case, limit, "chars", row["characters"], "def", row["first_def"], "finish", row["finish"],
                  "same", row["starts_the_same"], "parseable", row["parseable"], "tests", row["test_functions"])

    for name, limit in (("auto", 24), ("auto", 512), ("none", 24)):
        for i, (body, check) in enumerate(history("mainframe-glimmer-1-history", 152)):
            body["max_tokens"] = limit
            if name == "none":
                body["tool_choice"] = name
            reply = client.stream(body)
            if reply["error"] or not reply["timings"] or not reply["usage"]:
                raise RuntimeError("Bad response")
            details = inspect(reply)
            row = dict(case=f"follow{i}" if i else "cold", choice=name, limit=limit,
                       **rates(reply), original_predicate=check(reply), total_s=reply["total_s"],
                       **{k: details[k] for k in ("characters", "reason_characters", "calls", "finish", "digest")})
            report["requests"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["case"], name, limit, "chars", row["characters"], "reason characters",
                  row["reason_characters"], "finish", row["finish"], "ok", row["original_predicate"])


if __name__ == "__main__":
    main()
