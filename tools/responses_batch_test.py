"""Check Responses API request isolation against an idle Mainframe server."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
import urllib.error
import urllib.request


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8083
base = f"http://127.0.0.1:{port}"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(path):
    with client.open(base + path, timeout=5) as response:
        return json.load(response)


def post(body):
    req = urllib.request.Request(base + "/v1/responses", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with client.open(req, timeout=180) as response:
        if not body.get("stream"):
            return json.load(response)
        events = [json.loads(line[6:]) for line in response if line.startswith(b"data: ")]
        assert [e["sequence_number"] for e in events] == list(range(len(events)))
        assert events[-1]["type"] == "response.completed", events[-1]
        answer = events[-1]["response"]
        assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == content(answer)
        return answer


def content(answer):
    return "".join(part["text"] for x in answer["output"] if x["type"] == "message" for part in x["content"])


def verify():
    health = get("/health")
    assert health["status"] == "ok" and health["arch"] in ("nemochonk", "deepseek")
    assert get("/v1/context")["n_ctx"] == health["max_ctx"]
    assert get("/v1/models/" + health["model"]) == get("/v1/models")["data"][0]
    slots = get("/props")["total_slots"]
    assert 1 <= slots <= 8 and not get("/stats")["active"]
    for field, value in [("priority", 101), ("priority", -2.25), ("thinking_budget_tokens", -2)]:
        try:
            post({"input": "Hello", field: value, "max_output_tokens": 1})
        except urllib.error.HTTPError as error:
            assert error.code == 400
            error.close()
        else:
            raise AssertionError(f"Bad {field} was accepted")
    print("PASS model details and invalid parameters")
    n = min(4, max(2, slots))
    sync = threading.Barrier(n)

    def send(i):
        label = ("LAKE", "MOSS", "FJORD", "WIND")[i]
        budget = (0, 7, 3, 0)[i]
        schema = {"type": "object", "properties": {"tag": {"type": "string", "enum": [label]}},
                  "required": ["tag"], "additionalProperties": False}
        body = {"input": 'Return the tag ' + label + ' in the requested JSON object.',
                "text": {"format": {"type": "json_schema", "name": "tag", "schema": schema}},
                "reasoning": {"effort": "low"}, "priority": i, "max_output_tokens": 80,
                "temperature": 0, "stream": i in (0, 1)}
        body["reasoning_budget_tokens" if i < 2 else "thinking_budget_tokens"] = budget
        sync.wait(timeout=10)
        out = post(body)
        used = out["usage"]
        thought = used["output_tokens_details"]["reasoning_tokens"]
        assert 0 <= thought <= budget, (i, thought, budget)
        assert used["total_tokens"] == used["input_tokens"] + used["output_tokens"]
        assert json.loads(content(out)) == {"tag": label}, out
        assert out["status"] == "completed" and not out["error"]
        return out["id"], (i, thought, budget)
    before = get("/stats")["decode_batches"]
    with ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(send, range(n)))
    assert len({key for key, _ in rows}) == n
    stats = get("/stats")
    assert slots == 1 or stats["decode_batches"] > before
    print("PASS distinct IDs, output schemas and per-request token counts", [row for _, row in rows])
    assert not stats["running"] and not stats["paused"] and not get("/status")["queued"]


if __name__ == "__main__":
    verify()
