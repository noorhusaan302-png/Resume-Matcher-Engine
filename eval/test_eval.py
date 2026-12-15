"""
test_eval.py - checks the evaluation scripts themselves, with no key, no engine and no network.

    python eval/test_eval.py

The statistics against values worked out by hand, the check of the judge's answer, the page's score
words, and the request to the judge against a stand-in server on this machine: the headers it sends,
a busy answer that is tried again, and a refused key.
"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"
import judge, metrics
from common import band, load_dataset

failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "   [%s]" % (detail,)))


near = lambda a, b: abs(a - b) < 1e-4
x, y = [1, 2, 3, 4, 5], [5, 6, 7, 8, 7]
check("Spearman with a tie: 8 / sqrt(95)", near(metrics.spearman(x, y), 0.8208), metrics.spearman(x, y))
check("Kendall tau-b with a tie: 7 / sqrt(90)", near(metrics.kendall(x, y), 0.7379), metrics.kendall(x, y))
check("both are 1 for the same order and -1 for the opposite", near(metrics.spearman(x, x), 1) and near(metrics.kendall(x, x[::-1]), -1))
lo, hi = metrics.bootstrap({"a": [(1, 2), (2, 3), (3, 5)], "b": [(4, 4), (5, 9)], "c": [(6, 1), (7, 8)]}, metrics.spearman, 300, 1)
check("bootstrap: an interval inside -1..1, the same for the same seed",
      -1 <= lo <= hi <= 1 and [lo, hi] == metrics.bootstrap({"a": [(1, 2), (2, 3), (3, 5)], "b": [(4, 4), (5, 9)], "c": [(6, 1), (7, 8)]}, metrics.spearman, 300, 1), (lo, hi))
check("missing keywords: whole words inside the other phrase", metrics.same_thing("Kafka", "Experience with Kafka") and metrics.same_thing("C++", "c++")
      and not metrics.same_thing("C", "C++") and not metrics.same_thing("Java", "JavaScript") and not metrics.same_thing("", "x"))
check("score words: 70 strong, 69.4 fair, 50 fair, 49.4 partial, 35 partial, 34.4 weak",
      [band(v) for v in (0.70, 0.694, 0.50, 0.494, 0.35, 0.344)] == ["strong", "fair", "fair", "partial", "partial", "weak"])
check("score words: 69.5 is shown as 70 and is strong, as on the page", band(0.695) == "strong" and band(0.345) == "partial")

good = '{"score": 62, "missing": ["Kafka", "3+ years of experience"], "summary": "Fair."}'
check("a good answer is read", judge.parse_answer(good) == {"score": 62, "missing": ["Kafka", "3+ years of experience"], "summary": "Fair."})
check("an answer inside a code fence is read", judge.parse_answer("```json\n" + good + "\n```")["score"] == 62)
for name, bad in (("text around the JSON", "Sure: " + good), ("a score over 100", good.replace("62", "140")), ("a score that is not whole", good.replace("62", "62.5")),
                  ("a missing field", '{"score": 62, "missing": []}'), ("an extra field", good[:-1] + ', "x": 1}'),
                  ("six missing items", json.dumps({"score": 1, "missing": list("abcdef"), "summary": ""})), ("missing that is not a list", good.replace('["Kafka", "3+ years of experience"]', '"Kafka"'))):
    try:
        judge.parse_answer(bad); check("refused: " + name, False)
    except ValueError:
        check("refused: " + name, True)
check("cost: tokens from the usage field times the price", near(judge.cost_usd("claude-sonnet-5-5", {"input_tokens": 1000000, "output_tokens": 100000}), 3.0))

resumes, jobs, pairs = load_dataset()
check("the set: every pair has its resume and its job, ids are unique", all(p["resume"] in resumes and p["job"] in jobs for p in pairs) and len(pairs) >= 60, len(pairs))
check("the set: every resume meets every job of its block", all(sum(q["resume"] == p["resume"] for q in pairs) == 8 for p in pairs))

# The split of the large set (split.py) and the before / after comparison on one half (halves.py).
import random
import halves, split as split_mod
from common import DATA
with open(os.path.join(DATA, "split_large.json")) as f: cut = json.load(f)
big_r, big_j, big_pairs = load_dataset("large")
check("split: every resume and every post of the large set is on exactly one side",
      set(cut["resumes"]) == set(big_r) and set(cut["jobs"]) == set(big_j) and set(cut["resumes"].values()) == {"tuning", "heldout"})
check("split: 34 resumes for tuning and 32 held out, 752 pairs each",
      [sum(v == h for v in cut["resumes"].values()) for h in ("tuning", "heldout")] == [34, 32]
      and [sum(cut["resumes"][p["resume"]] == h for p in big_pairs) for h in ("tuning", "heldout")] == [752, 752])
check("split: what was read before the cut is on the tuning side",
      all(cut["resumes"][r] == "tuning" for r in split_mod.PINNED["resumes"]) and all(cut["jobs"][j] == "tuning" for j in split_mod.PINNED["jobs"]))
again = split_mod.halves(big_r, lambda i: cut["resume_strata"][i], split_mod.PINNED["resumes"], random.Random(split_mod.SEED))
check("split: the same seed gives the same cut", again == cut["resumes"])
toy = [{"id": "%s%d" % (r, k), "resume": r} for r in "abc" for k in range(4)]
truth = dict(zip([p["id"] for p in toy], [90, 60, 40, 10, 80, 75, 30, 5, 72, 50, 20, 0]))
same = {k: v / 100 for k, v in truth.items()}
rev = {p["id"]: (100 - truth[p["id"]]) / 100 for p in toy}
res = halves.compare(toy, rev, same, truth, 200, 1)["measures"]
check("halves: an engine that gives the judge's own scores: Spearman 1, same word 100%, strong found and right, difference 0 points",
      near(res["spearman_all"]["after"], 1) and near(res["spearman_within"]["after"], 1) and near(res["band_accuracy"]["after"], 1)
      and near(res["strong_precision"]["after"], 1) and near(res["strong_recall"]["after"], 1) and near(res["ndcg10"]["after"], 1)
      and near(res["top1"]["after"], 1) and near(res["mean_abs_diff"]["after"], 0), res["spearman_all"])
check("halves: the opposite order: Spearman -1, and the paired difference is 2 in every draw",
      near(res["spearman_all"]["before"], -1) and near(res["spearman_all"]["difference"], 2)
      and near(res["spearman_all"]["difference_ci95"][0], 2) and res["spearman_all"]["share_of_draws_not_better"] == 0, res["spearman_all"])
res = halves.compare(toy, same, same, truth, 200, 1)["measures"]
check("halves: the same engine twice: every difference is 0 and it is never counted as better",
      all(near(res[m]["difference"], 0) and res[m]["share_of_draws_not_better"] == 1 for m in halves.MEASURES if res[m]["difference"] == res[m]["difference"]))
half = dict(same, a0=0.2)                                         # one strong pair missed
res = halves.compare(toy, same, half, truth, 0, 1)
check("halves: one of four strong pairs missed: recall 3/4, precision still 1; non-trivial pairs are set by the judge and the first engine",
      near(res["measures"]["strong_recall"]["after"], 0.75) and near(res["measures"]["strong_precision"]["after"], 1) and res["nontrivial_pairs"] == 7, res["nontrivial_pairs"])


# The request itself, against a stand-in for the API on this machine.
seen = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        seen.append((dict(self.headers), body, self.path))
        key = self.headers.get("x-api-key")
        if key != "test-key-not-real":
            code, out, extra = 401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}, {}
        elif len(seen) == 1:
            code, out, extra = 529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}, {"retry-after": "0"}
        else:
            code, out, extra = 200, {"type": "message", "model": body["model"], "stop_reason": "end_turn",
                                     "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": good}],
                                     "usage": {"input_tokens": 1200, "output_tokens": 300}}, {}
        data = json.dumps(out).encode()
        self.send_response(code)
        for k, v in dict({"content-type": "application/json", "content-length": str(len(data))}, **extra).items(): self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)


srv = HTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()
judge.API_URL = "http://127.0.0.1:%d/v1/messages" % srv.server_port
body = {"model": "claude-sonnet-5-5", "max_tokens": 100, "system": judge.RUBRIC, "messages": [{"role": "user", "content": "x"}],
        "output_config": {"format": {"type": "json_schema", "schema": judge.SCHEMA}}}
resp = judge.ask_api(body, "test-key-not-real")
text = "".join(b.get("text", "") for b in resp["content"] if b["type"] == "text")
check("request: a busy answer (529) is tried again, then the answer is read past the thinking block", len(seen) == 2 and judge.parse_answer(text)["score"] == 62, len(seen))
h = {k.lower(): v for k, v in seen[-1][0].items()}
check("request: POST /v1/messages with x-api-key, anthropic-version and a JSON content type",
      seen[-1][2] == "/v1/messages" and h.get("x-api-key") == "test-key-not-real" and h.get("anthropic-version") == judge.API_VERSION and h.get("content-type") == "application/json", h)
check("request: no temperature is sent, and the answer format is asked for", "temperature" not in seen[-1][1] and seen[-1][1]["output_config"]["format"]["type"] == "json_schema")
try:
    judge.ask_api(body, "another-wrong-key"); check("request: a refused key stops the run", False)
except judge.Stop as e:
    check("request: a refused key stops the run at once, and the key is not in the message", "401" in str(e) and "another-wrong-key" not in str(e) and len(seen) == 3, str(e))
srv.shutdown()

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
