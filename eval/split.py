"""
split.py - cuts the large set into a tuning half and a held-out half, before any scoring rule is changed.

    python eval/split.py            # writes eval/data/split_large.json (the same file every time: fixed seed)

Resumes: the 66 are put in strata (software or not, and plain / hard / written for the evaluation), and
each stratum is cut in two at random. A resume is on one side only, so no pair of a held-out resume is
ever used to choose a rule or a number.

Job posts: the 134 are cut in two the same way, by family. Posts cannot be kept apart from the held-out
resumes (every resume is paired with posts of both halves), so this second cut is for a stricter check:
held-out resumes against held-out posts are pairs where neither text was read or tuned on.

PINNED lists the texts that had been printed and read before this file was written. They go to the
tuning side, whatever the draw says; the rest of each stratum is drawn around them.

The cut reads ids, families and kinds only: no engine score and no judge score.
"""
import json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, load_dataset

SEED = 20261213
NON_SOFTWARE = {"warehouse", "driver", "nursing", "accounting", "hospitality"}
PINNED = {"resumes": ["backend-java-r1", "backend-java-r2", "embedded-drivers-r1", "embedded-drivers-r2",
                      "nursing-hospital-r1", "nursing-hospital-r2"],
          "jobs": ["backend-java-1", "embedded-firmware-1", "warehouse-forklift-1", "nursing-hospital-1", "accounting-audit-1"]}


def halves(items, stratum, pinned, rng):
    """items: ids. -> {id: "tuning" | "heldout"}. Each stratum is cut in two; an odd one out goes to tuning."""
    out, groups = {}, {}
    for i in sorted(items): groups.setdefault(stratum(i), []).append(i)
    for key in sorted(groups):
        ids = groups[key]
        fixed = [i for i in ids if i in pinned]
        free = [i for i in ids if i not in pinned]
        rng.shuffle(free)
        n_tuning = max((len(ids) + 1) // 2, len(fixed))
        for i in fixed: out[i] = "tuning"
        for k, i in enumerate(free): out[i] = "tuning" if k < n_tuning - len(fixed) else "heldout"
    return out


def main():
    resumes, jobs, pairs = load_dataset("large")
    rng = random.Random(SEED)
    kind = lambda r: r["kind"] if r.get("kind") in ("plain", "hard") else "written for the evaluation"
    field = lambda x: "non-software" if x["family"] in NON_SOFTWARE else "software"
    r_half = halves(resumes, lambda i: "%s, %s" % (field(resumes[i]), kind(resumes[i])), PINNED["resumes"], rng)
    j_half = halves(jobs, lambda i: jobs[i]["family"], PINNED["jobs"], rng)
    out = {"seed": SEED, "pinned_to_tuning": PINNED,
           "resume_strata": {i: "%s, %s" % (field(resumes[i]), kind(resumes[i])) for i in sorted(resumes)},
           "resumes": dict(sorted(r_half.items())), "jobs": dict(sorted(j_half.items()))}
    path = os.path.join(DATA, "split_large.json")
    with open(path, "w") as f: json.dump(out, f, indent=1)
    n = lambda d, v: sum(x == v for x in d.values())
    print("resumes: %d tuning, %d held out.  job posts: %d tuning, %d held out" % (n(r_half, "tuning"), n(r_half, "heldout"), n(j_half, "tuning"), n(j_half, "heldout")))
    for name, pick in (("tuning resumes", lambda p: r_half[p["resume"]] == "tuning"), ("held-out resumes", lambda p: r_half[p["resume"]] == "heldout"),
                       ("tuning resumes x tuning posts", lambda p: r_half[p["resume"]] == "tuning" and j_half[p["job"]] == "tuning"),
                       ("held-out resumes x held-out posts", lambda p: r_half[p["resume"]] == "heldout" and j_half[p["job"]] == "heldout")):
        print("%-36s %4d pairs" % (name, sum(pick(p) for p in pairs)))
    strata = sorted(set(out["resume_strata"].values()))
    for s in strata:
        ids = [i for i in resumes if out["resume_strata"][i] == s]
        print("  %-40s %d tuning, %d held out" % (s, sum(r_half[i] == "tuning" for i in ids), sum(r_half[i] == "heldout" for i in ids)))
    print("wrote " + os.path.relpath(path))


if __name__ == "__main__":
    main()
