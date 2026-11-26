"""
test_server.py - check a running server.

    ./gpt2 --serve &            # start it first
    python test_server.py       # or: python test_server.py http://host:port

Uses only the standard library.
"""
import json, sys, urllib.error, urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8080"
failed = 0


def call(path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode()
        except OSError:
            return e.code, ""


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + name + ("  " + str(detail) if detail and not ok else ""))


code, text = call("/health")
check("GET /health", code == 200 and text.strip() == "ok", (code, text))

code, text = call("/")
check("GET / serves the demo page", code == 200 and "<html" in text.lower(), code)

code, text = call("/v1/models")
check("GET /v1/models", code == 200 and json.loads(text)["data"][0]["id"] == "gpt2", (code, text))

body = {"model": "gpt2", "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}
code, text = call("/v1/completions", body)
first = json.loads(text) if code == 200 else {}
ok = code == 200 and first["object"] == "text_completion" and first["usage"]["completion_tokens"] <= 8 \
     and isinstance(first["choices"][0]["text"], str) and first["choices"][0]["finish_reason"] in ("length", "stop")
check("POST /v1/completions", ok, (code, text[:200]))

code, text = call("/v1/completions", body)
check("temperature 0 gives the same text twice",
      code == 200 and json.loads(text)["choices"][0]["text"] == first["choices"][0]["text"])

code, text = call("/v1/completions", dict(body, stream=True))
events = [l[6:] for l in text.split("\n") if l.startswith("data: ")]
pieces = "".join(json.loads(e)["choices"][0]["text"] for e in events if e != "[DONE]")
check("streaming gives the same text and ends with [DONE]",
      code == 200 and events and events[-1] == "[DONE]" and pieces == first["choices"][0]["text"], text[:200])

code, text = call("/v1/completions", {"prompt": "café 日本 \U0001F600", "max_tokens": 6})
check("non-English prompt returns valid JSON", code == 200 and "choices" in json.loads(text), (code, text[:200]))

for name, kwargs in [("missing prompt", {"body": {"max_tokens": 5}}),
                     ("prompt is not a string", {"body": {"prompt": 5}}),
                     ("max_tokens too large", {"body": {"prompt": "hi", "max_tokens": 100000}}),
                     ("temperature out of range", {"body": {"prompt": "hi", "temperature": 50}}),
                     ("prompt longer than the context", {"body": {"prompt": "word " * 1200}}),
                     ("body is not JSON", {"raw": b"hello"})]:
    code, text = call("/v1/completions", **kwargs)
    check("400 when " + name, code == 400 and "error" in json.loads(text), (code, text[:200]))

code, _ = call("/v1/completions", raw=b"x" * 70000)
check("413 when the body is over 64 KB", code == 413, code)
code, _ = call("/nope")
check("404 for an unknown path", code == 404, code)

code, text = call("/stats")
check("GET /stats counts completions", code == 200 and json.loads(text)["completions"] >= 4, (code, text))

print("\nALL PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
