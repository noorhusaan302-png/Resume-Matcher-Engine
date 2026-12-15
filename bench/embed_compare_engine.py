"""
embed_compare_engine.py - asks the real engine for everything in a match that does not depend on the
embedding model, so embed_compare.py can swap the embedding and keep the rest.

The engine (./engine --serve, real MiniLM weights) is started in a temp folder, the jobs are added, and
for every resume against every job it is asked for:

  - the lines it cut the resume and the job post into, and each job line's kind
    (required / preferred / responsibility / other);
  - the two scorer features that come from the skills list and not from the model
    ("skill" and "has_skills");
  - the keyword (BM25) ranking of the jobs for that resume;
  - its own MiniLM numbers for the same things (best cosine, mean of the top three, requirement score,
    fit, candidate lists, top ten), kept only to check the Python reimplementation against.

Nothing here knows about Qwen3. Only Python's standard library.
"""
import gzip, json, os, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request

KINDS = ["required", "preferred", "responsibility", "other"]
CHUNK = 40                      # jobs per scoring request: /v1/match returns at most 50


class Engine:
    """One engine process in its own folder. The embedding cache is kept in cache_dir between runs."""

    def __init__(self, root, cache_dir, port):
        self.base = "http://127.0.0.1:%d" % port
        binary = os.path.abspath(os.environ.get("ENGINE", os.path.join(root, "engine")))
        if not os.path.exists(binary):
            raise SystemExit("no engine at %s (run: make engine)" % binary)
        if not os.path.exists(os.path.join(root, "minilm.bin")):
            raise SystemExit("no minilm.bin in %s (run: python scripts/export_minilm.py)" % root)
        self.work = tempfile.mkdtemp(prefix="embed_compare_")
        for name in ("minilm.bin", "minilm_vocab.txt", "scorer.txt"):
            if os.path.exists(os.path.join(root, name)):
                os.symlink(os.path.realpath(os.path.join(root, name)), os.path.join(self.work, name))
        os.makedirs(cache_dir, exist_ok=True)
        os.symlink(os.path.join(os.path.abspath(cache_dir), "engine_minilm_cache.bin"), os.path.join(self.work, "embed_cache.bin"))
        self.proc = subprocess.Popen([binary, "--serve", "--port", str(port), "--jobs", self.work + "/jobs.json", "--bulk-dir", self.work + "/bulk"],
                                     cwd=self.work, stdout=open(self.work + "/server.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise SystemExit("the engine stopped right after starting (is port %d taken?)" % port)
            try:
                urllib.request.urlopen(self.base + "/health", timeout=1)
                return
            except OSError:
                time.sleep(0.1)
        self.close()
        raise SystemExit("the engine did not answer on port %d" % port)

    def call(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                reply = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise SystemExit("%s answered %d: %s" % (path, e.code, e.read().decode(errors="replace")[:300]))
        if isinstance(reply, dict) and (reply.get("error") or reply.get("warning")):
            raise SystemExit("%s reported: %s" % (path, reply.get("error") or reply.get("warning")))
        return reply

    def close(self):
        self.proc.terminate()
        self.proc.wait()
        shutil.rmtree(self.work, ignore_errors=True)


class Texts:
    """Every distinct line once; the rest of the file refers to lines by number."""

    def __init__(self):
        self.list, self.index = [], {}

    def id(self, s):
        if s not in self.index:
            self.index[s] = len(self.list)
            self.list.append(s)
        return self.index[s]


def _pair(job, texts):
    """One job of a match reply -> what the comparison keeps of it."""
    reqs = []
    for q in job["requirements"]:
        f = q["features"]
        reqs.append([texts.id(q["text"]), KINDS.index(q["kind"]), f["skill"], f["has_skills"], f["cos"], f["cos3"], q["score"]])
    return {"fit": job["fit"], "reqs": reqs}


def extract(root, cache_dir, name, jobs, resumes, wanted, port, retrieval, log=print):
    """jobs, resumes: lists of {"id", "text", ...}. wanted: resume id -> set of job ids to score.
    retrieval: also keep the engine's candidate lists and top tens (the recall bench needs them).
    -> a dict, also written to cache_dir/engine_<name>.json.gz and read from there the next time."""
    path = os.path.join(cache_dir, "engine_%s.json.gz" % name)
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    t0 = time.time()
    eng = Engine(root, cache_dir, port)
    texts = Texts()
    out = {"name": name, "kinds": KINDS, "jobs": {}, "job_order": [], "resumes": {}, "pairs": {}, "retrieval": {}}
    try:
        stats = eng.call("/stats")
        out["engine"] = {"scoring": stats.get("scoring"), "vector_store": stats.get("vector_store")}
        if stats.get("scoring") != "trained":
            raise SystemExit("the engine is not using the trained scorer (no scorer.txt?)")
        ours = {}                                                 # the server's job id -> our id
        for j in jobs:
            made = eng.call("/v1/jobs", {"title": j["title"], "company": j.get("company", ""), "text": j["text"]})
            if made["id"] in ours:
                raise SystemExit("jobs %s and %s are the same post" % (ours[made["id"]], j["id"]))
            ours[made["id"]] = j["id"]
            out["jobs"][j["id"]] = {"server_id": made["id"], "incomplete": bool(made.get("incomplete")), "title_only": bool(made.get("title_only"))}
            out["job_order"].append(j["id"])
        theirs = {v: k for k, v in ours.items()}
        log("  %s: %d jobs added in %.0f s" % (name, len(jobs), time.time() - t0))

        for n, r in enumerate(resumes):
            want = [j["id"] for j in jobs if j["id"] in wanted[r["id"]]]
            lines = None
            for at in range(0, len(want), CHUNK):
                part = set(want[at:at + CHUNK])
                # "dense" keeps every job in the ranking; "keyword" would drop a job that shares no word with the resume.
                m = eng.call("/v1/match", {"resume": r["text"], "top_k": 50, "candidates": len(jobs), "retrieve": "dense", "llm": False,
                                           "exclude": [theirs[j["id"]] for j in jobs if j["id"] not in part]})
                lines = m["resume_text_lines"]
                if len(m["jobs"]) != len(part):
                    raise SystemExit("%s: asked for %d jobs, got %d" % (r["id"], len(part), len(m["jobs"])))
                for job in m["jobs"]:
                    out["pairs"]["%s\t%s" % (r["id"], ours[job["id"]])] = _pair(job, texts)
            out["resumes"][r["id"]] = {"lines": [texts.id(s) for s in lines]}
            if retrieval:
                got = {}
                for how in ("keyword", "dense", "hybrid"):
                    s1 = eng.call("/v1/match", {"resume": r["text"], "retrieve": how, "candidates": len(jobs), "debug": True, "top_k": 1, "llm": False})
                    e2e = eng.call("/v1/match", {"resume": r["text"], "retrieve": how, "top_k": 10, "llm": False})
                    got[how] = {"candidates": [ours[i] for i in s1["candidate_ids"]],
                                "top": [[ours[x["id"]], x["fit"]] for x in e2e["jobs"]]}
                out["retrieval"][r["id"]] = got
            if (n + 1) % 12 == 0 or n + 1 == len(resumes):
                log("  %s: %d of %d resumes, %.0f s" % (name, n + 1, len(resumes), time.time() - t0))
    finally:
        eng.close()
    out["texts"] = texts.list
    os.makedirs(cache_dir, exist_ok=True)
    with gzip.open(path + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


if __name__ == "__main__":
    sys.exit("this file is a helper of bench/embed_compare.py; run that")
