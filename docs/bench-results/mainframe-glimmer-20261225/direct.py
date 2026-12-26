"""Verify direct responses with tools on an idle Glimmer server. No tools run."""
import argparse
import hashlib
import json
from pathlib import Path

from bench import Client, rates
from bench_coder import assistant, exact_tool, history, query, request, result


def trials():
    for step, (body, check) in enumerate(history("mainframe-glimmer-1-history", 152)):
        yield f"history{step}", body, check

    def plain(answer):
        return answer["text"].strip() == "391" and not answer["calls"] and answer["finish"] == "stop"

    def structured(answer):
        return (json.loads(answer["text"]) == {"value": 391} and not answer["calls"] and
                answer["finish"] == "stop")

    schema = {"type": "json_schema", "json_schema": {"name": "number", "strict": True,
              "schema": {"type": "object", "properties": {"value": {"type": "integer"}},
                         "required": ["value"], "additionalProperties": False}}}
    # Use distinct early markers so these exercise the request parser from scratch.
    for i, overrides in enumerate(({"reasoning_effort": "none"}, {"reasoning_effort": "off"},
                                  {"enable_thinking": False}, {"reasoning": {"effort": "none"}},
                                  {"chat_template_kwargs": {"enable_thinking": False}})):
        body = request(query(f"short-{i}", "What is 17 times 23? Reply with only the number. Do not use tools."), 24)
        del body["reasoning_effort"]
        body.update(overrides)
        body["tool_choice"] = "auto"
        yield f"plain{i}", body, plain

    tool = "read_file"
    check = exact_tool(tool, {"path": "values.txt"})
    for i, choice in enumerate(("auto", "required", {"type": "function", "function": {"name": tool}})):
        msg = query(f"call-{i}", "Call read_file to inspect values.txt now. Use one tool, no commentary.")
        call = request(msg, 96)
        call["tool_choice"] = choice
        yield f"call{i}", call, check

    msg = query("after-call", "Inspect values.txt. Return only the number on its last line.")
    msg += [assistant(tool, {"path": "values.txt"}, 1), result("123\n451\n391", 1)]
    for i, choice in enumerate(("auto", "none")):
        body = request(msg, 24)
        body["tool_choice"] = choice
        yield f"after{i}", body, plain

    for i, fmt in enumerate((schema, {"type": "json_object"})):
        body = request(query(f"structured-{i}", "Calculate 17 times 23. Put the result in a JSON "
                            "object with only the integer field value. Do not call tools."), 64)
        body["response_format"] = fmt
        yield f"json{i}", body, structured
    body = request(query("call-before-json", "First call read_file to inspect values.txt. "
                         "You will supply a final number only after the tool returns."), 96)
    body["response_format"] = schema
    yield "call-with-schema", body, check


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
    before = client.get("/stats")["tokens_total"]
    rows = []
    data = dict(settings=args.settings, version=health["version"], context=health["max_ctx"], requests=rows)
    for name, body, check in trials():
        reply = client.stream(body)
        if reply["error"] or not reply["timings"] or not reply["usage"]:
            raise RuntimeError(f"No response for {name}")
        try:
            ok = check(reply)
        except (ValueError, KeyError, TypeError):
            ok = False
        digest = [reply["text"], [call["function"] for call in reply["calls"]]]
        row = dict(name=name, valid=ok and not reply["think"], answer_ok=ok,
                   reason_characters=len(reply["think"]), calls=len(reply["calls"]), finish=reply["finish"],
                   digest=hashlib.sha256(json.dumps(digest).encode()).hexdigest(), **rates(reply),
                   wall_s=reply["total_s"], ttft_s=reply["ttft_s"])
        rows.append(row)
        args.out.write_text(json.dumps(data, indent=2) + "\n")
        print(name, "valid", row["valid"], "reason characters", row["reason_characters"],
              "calls", row["calls"], row["finish"], row["output_tokens"], "tokens", flush=True)
    data["extra_tokens"] = client.get("/stats")["tokens_total"] - before - sum(r["output_tokens"] for r in rows)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("Validated", sum(r["valid"] for r in rows), "of", len(rows), "extra", data["extra_tokens"])
    if data["extra_tokens"] or not all(r["valid"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
