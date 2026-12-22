import json, threading, urllib.request, sys
B = "http://127.0.0.1:8083"
def post(body):
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
u = lambda t: {"role": "user", "content": t}
def one(i): return post({"messages": [u(f"Repeat exactly: token-{i}-{i * 37}")], "temperature": 0, "reasoning_effort": "none"})["choices"][0]["message"]
for rnd in range(2):
    res = {}
    ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, one(i))) for i in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    for i in range(4): print("at once", rnd, i, repr(res[i].get("content"))[:160], "| think:", repr(res[i].get("reasoning_content"))[:80])
for i in range(4):
    m = one(i); print("alone", i, repr(m.get("content"))[:160], "| think:", repr(m.get("reasoning_content"))[:80])
