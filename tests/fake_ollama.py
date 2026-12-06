"""
fake_ollama.py - a stand-in for an Ollama server, for tests. No model: it answers
/api/chat with a fixed kind of reply, so every case can be forced.

    python tests/fake_ollama.py 11500 [mode]

mode:  ok        a proper answer (the score is the number of requirement lines x 5).
                 A retrieval prompt (--llm-rag) is answered with cites and gaps too: it cites
                 every line it was shown plus L999, and lists every "(nothing found)" requirement
                 plus requirement 99, so the engine's check on those can be tested.
       fail:N    the first N requests get a 500, then ok
       garbage   replies that are not the JSON that was asked for
       slow:S    waits S seconds before answering

GET /count returns how many chat requests came in; GET /last returns the last prompt.
"""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 11500
MODE = sys.argv[2] if len(sys.argv) > 2 else "ok"
state = {"count": 0, "last": "", "fail_left": int(MODE.split(":")[1]) if MODE.startswith("fail:") else 0}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self.send(200, {"models": [{"name": "test-model:latest"}]})
        elif self.path == "/count":
            self.send(200, {"count": state["count"]})
        elif self.path == "/last":
            self.send(200, {"prompt": state["last"]})
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        if self.path != "/api/chat":
            return self.send(404, {"error": "not found"})
        state["count"] += 1
        prompt = req["messages"][-1]["content"]
        state["last"] = prompt
        if req.get("model") != "test-model":
            return self.send(404, {"error": "model '%s' not found" % req.get("model")})
        if state["fail_left"] > 0:
            state["fail_left"] -= 1
            return self.send(500, {"error": "the model is still loading"})
        if MODE.startswith("slow:"):
            time.sleep(float(MODE.split(":")[1]))
        if MODE == "garbage":
            return self.send(200, {"message": {"role": "assistant", "content": "Sure! I think this resume is great."}})
        if "<<<EVIDENCE" in prompt:
            import re
            ev = prompt.split("<<<EVIDENCE")[1].split("EVIDENCE>>>")[0]
            title = prompt.split("Title: ")[1].split("\n")[0]
            reqs = re.findall(r"^(\d+)\. Requirement:", ev, re.M)
            shown = [int(n) for n in re.findall(r"Resume line L(\d+):", ev)]
            missing = [int(n) for n, rest in re.findall(r"^(\d+)\. Requirement:[^\n]*\n   Resume line: (\(nothing found\))", ev, re.M)]
            return self.send(200, {"message": {"role": "assistant", "content": json.dumps(
                {"reason": "Read %d requirements for %s from retrieved lines." % (len(reqs), title),
                 "cites": shown[:2] + [999] + shown[:1], "gaps": missing + [99], "score": min(100, len(reqs) * 5)})}})
        job = prompt.split("<<<JOB")[1].split("JOB>>>")[0]
        lines = sum(1 for l in job.split("\n") if l[:1].isdigit())
        title = job.split("Title: ")[1].split("\n")[0]
        self.send(200, {"message": {"role": "assistant", "content": json.dumps(
            {"reason": "Read %d requirements for %s." % (lines, title), "score": min(100, lines * 5)})}})


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
