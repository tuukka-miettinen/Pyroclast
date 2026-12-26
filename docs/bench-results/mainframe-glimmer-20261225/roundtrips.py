"""Test direct answers and function calls on two local APIs with synthetic data.

Every reply to a function call is a fixture. No function is executed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from bench import Client


def function(name, description, field):
    return dict(type="function", name=name, description=description,
                parameters=dict(type="object", required=[field], additionalProperties=False,
                                properties={field: {"type": "string"}}))


TOOLS = [function("shelf_count", "Look up the available quantity for a stock code.", "sku"),
         function("departure_time", "Return the next departure at a stop.", "station"),
         function("sensor_state", "Look up the current reading on the named meter.", "meter")]
CASES = (
    (0, "PN-47", "59"),
    (1, "Tampere", "12:45"),
    (2, "indoor", "22"),
    (1, "Vaasa", "08:10"),
    (2, "outdoor", "-11"),
    (0, "TK-08", "105"),
)


def post(base, api, body):
    request = urllib.request.Request(f"{base}/v1/{api}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=100) as response:
        return json.load(response)


def exercise(base, api, index, case):
    which, value, answer = case
    tool = TOOLS[which]
    field = tool["parameters"]["required"][0]
    name = tool["name"]
    text = (f"[Request {index}] Use {name} with {field}={value}. Make one function call. "
            "After receiving its result, return the value field exactly, with no extra text.")
    messages = [dict(role="user", content=text)]
    responses = api == "responses"
    body = dict(temperature=0, tool_choice="auto")
    if responses:
        body.update(input=messages, tools=TOOLS, reasoning=dict(effort="none"))
    else:
        body.update(messages=messages, tools=[dict(type="function", function={
            k: v for k, v in t.items() if k != "type"}) for t in TOOLS], reasoning_effort="none")
    cap = "max_output_tokens" if responses else "max_tokens"
    for turn in range(2):
        body[cap] = 24 if turn else 100
        start = time.monotonic()
        result = post(base, api, body)
        elapsed = time.monotonic() - start
        usage = result["usage"]
        if responses:
            items = result["output"]
            calls = [x for x in items if x["type"] == "function_call"]
            text = "".join(p["text"] for x in items if x["type"] == "message" for p in x["content"])
            reason = any(x["type"] == "reasoning" for x in items)
            fields = [(c["name"], c["arguments"]) for c in calls]
            n = usage["output_tokens"]
            read = usage["input_tokens"] - usage["input_tokens_details"]["cached_tokens"]
            done = result["status"] == "completed"
        else:
            choice = result["choices"][0]
            m = choice["message"]
            text = m.get("content") or ""
            reason = bool(m.get("reasoning_content") or m.get("reasoning"))
            calls = m.get("tool_calls") or []
            fields = [(c["function"]["name"], c["function"]["arguments"]) for c in calls]
            n = usage["completion_tokens"]
            read = usage["prompt_tokens"] - usage["prompt_tokens_details"]["cached_tokens"]
            done = choice["finish_reason"] == ("stop" if turn else "tool_calls")
        if turn:
            correct = not calls and text.strip() == answer
        else:
            try:
                correct = (len(fields) == 1 and fields[0][0] == name and
                           json.loads(fields[0][1]) == {field: value})
            except (TypeError, ValueError):
                correct = False
        digest = hashlib.sha256(json.dumps([text, fields]).encode()).hexdigest()
        yield dict(api=api, case=index, turn=turn, valid=done and correct and not reason,
                   content_ok=correct, reasoning=reason, done=done, output_tokens=n,
                   read_tokens=read, wall_s=round(elapsed, 4), digest=digest)
        if turn or not correct or not done:
            return
        output = json.dumps({"value": answer})
        if responses:
            messages.extend(items)
            messages.append(dict(type="function_call_output", call_id=calls[0]["call_id"], output=output))
        else:
            messages.append(m)
            messages.append(dict(role="tool", tool_call_id=calls[0]["id"], content=output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    args = parser.parse_args()
    client = Client(args.base)
    health = client.get("/health")
    if health.get("arch") != "muse" or health["status"] != "ok" or client.get("/status")["busy"]:
        raise SystemExit("Expected idle Muse")
    args.out.touch(exist_ok=False)
    initial = client.get("/stats")["tokens_total"]
    rows = []
    data = dict(settings=args.settings, version=health["version"], context=health["max_ctx"],
                requests=rows, expected=4 * len(CASES), complete=False)
    for api in ("chat/completions", "responses"):
        for i, case in enumerate(CASES):
            for row in exercise(args.base, api, i, case):
                rows.append(row)
                args.out.write_text(json.dumps(data, indent=2) + "\n")
                print(api, i, row["turn"], "valid", row["valid"], "content", row["content_ok"],
                      "reasoning", row["reasoning"], "done", row["done"], "read", row["read_tokens"])
    data["extra_tokens"] = client.get("/stats")["tokens_total"] - initial - sum(r["output_tokens"] for r in rows)
    data["complete"] = True
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("Validated", sum(r["valid"] for r in rows), "of", data["expected"], "extra", data["extra_tokens"])
    if data["extra_tokens"] or len(rows) < data["expected"] or not all(r["valid"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
