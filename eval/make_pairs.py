"""
make_pairs.py - draws the large evaluation set: about 1,500 resume and job pairs.

    python eval/make_pairs.py            # writes eval/data/pairs_large.jsonl (same file every time: fixed seed)

Resumes: the 48 of the recall bench and the 18 in eval/data. Job posts: the 120 of the bench and the 14
in eval/data. Each has a family (backend, nursing, ...). For every resume, jobs are drawn at random from
three groups, eight from each where the group has that many:

  same      the resume's own family
  adjacent  a neighbouring family (NEAR below, written down before any score was looked at)
  far       every other family

The draw uses the families only. No engine score and no judge score is read here, so the set is not
shaped by the thing it measures.
"""
import json, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, ROOT, read_jsonl, write_jsonl

SEED, PER_GROUP = 20261212, 8
NEAR = {"backend": ["frontend", "data", "devops"], "frontend": ["backend", "mobile"], "mobile": ["frontend", "backend"],
        "devops": ["backend", "security", "embedded"], "data": ["backend", "ml"], "ml": ["data", "backend"],
        "security": ["devops", "backend"], "embedded": ["devops", "backend"], "warehouse": ["driver"], "driver": ["warehouse"]}


def job_level(title):
    t = title.lower()
    if re.search(r"\b(intern|co-op|extern)", t): return "intern"
    if re.search(r"\b(junior|associate|entry|tier 1|trainee|new grad)", t): return "junior"
    if re.search(r"\b(senior|staff|lead|principal|manager|supervisor)", t): return "senior"
    return "mid"


def main():
    with open(os.path.join(ROOT, "bench", "resumes.json"), encoding="utf-8") as f: resumes = json.load(f)
    with open(os.path.join(ROOT, "bench", "jobs.json"), encoding="utf-8") as f: jobs = json.load(f)
    resumes += read_jsonl(os.path.join(DATA, "resumes.jsonl"))
    jobs += read_jsonl(os.path.join(DATA, "jobs.jsonl"))
    rng, pairs = random.Random(SEED), []
    for r in sorted(resumes, key=lambda x: x["id"]):
        groups = {"same": [], "adjacent": [], "far": []}
        for j in sorted(jobs, key=lambda x: x["id"]):
            groups["same" if j["family"] == r["family"] else "adjacent" if j["family"] in NEAR.get(r["family"], []) else "far"].append(j)
        for name, pool in groups.items():
            for j in rng.sample(pool, min(PER_GROUP, len(pool))):
                pairs.append({"id": "%s__%s" % (r["id"], j["id"]), "resume": r["id"], "job": j["id"], "stratum": name,
                              "resume_family": r["family"], "job_family": j["family"], "resume_kind": r.get("kind") or r.get("level", ""),
                              "job_level": j.get("level") or job_level(j["title"])})
    write_jsonl(os.path.join(DATA, "pairs_large.jsonl"), pairs)
    count = lambda key: ", ".join("%s %d" % (v, sum(p[key] == v for p in pairs)) for v in sorted({p[key] for p in pairs}))
    print("%d pairs, %d resumes, %d jobs" % (len(pairs), len({p["resume"] for p in pairs}), len({p["job"] for p in pairs})))
    print("groups: " + count("stratum"))
    print("job level: " + count("job_level"))
    print("resume kind: " + count("resume_kind"))


if __name__ == "__main__":
    main()
