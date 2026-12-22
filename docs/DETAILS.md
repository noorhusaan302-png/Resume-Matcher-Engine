# Resume-Matcher-Engine: the full details

The short version is the [README](../README.md). This page has everything else: every measurement, every flag, the API, and the limits.

## Try it online

**[resume-matcher-engine.onrender.com](https://resume-matcher-engine.onrender.com)**

Add a resume and press Match. It is ranked against the internships that are open right now, with nothing to install. The page runs on a free server with a tenth of a CPU core, so it is slow: the first visit after 15 quiet minutes takes about a minute to wake up, and a match against 1,352 jobs took 11 to 19 seconds there (on a laptop it is under a second). That copy runs with `--public`: it only matches. To add your own job posts or match many resumes at once, run it yourself as below. See [Public Mode](#public-mode).

## Try it in a few minutes

Paste a resume and some job posts. It ranks the jobs by fit and shows, line by line, what the resume covers and what it is missing. Runs on a laptop, no GPU needed.

```bash
git clone https://github.com/noorhusaan302-png/Resume-Matcher-Engine
cd Resume-Matcher-Engine
python3 -m venv venv && source venv/bin/activate
pip install torch transformers numpy regex

python scripts/export_minilm.py     # downloads the model once (90 MB)
make engine
./engine --serve --live     # then open http://127.0.0.1:8080
```

1. Drop a resume on the left box. PDF, Word, a screenshot, or pasted text all work. Each one you add shows as a small page icon; the one with the blue outline is the one that gets matched. A PDF is shown as the PDF itself.
2. Add job posts on the right: drop the files (each becomes a job, named after its file), or press "add as text" to type a title, company and description.
3. Press **Match**. On any job, press **View highlights**. Your resume opens full screen with the lines that answered the job marked in yellow. If the resume was a PDF, the marks are drawn on the PDF pages themselves. Click a mark and the panel on the right lists the requirements it answered. Esc closes it. "Missing keywords" lists what the job names and the resume does not: a required licence, certification or degree and a gap in years first, then named skills, then the phrases of the requirements that were not met. Every card with a score under 100% has that row. Open "line by line" to see every requirement with its score.

`--live` fills the engine with the internships that are open right now and keeps them fresh, so step 2 is optional: the list comes from the SimplifyJobs and vanshb03 lists, and filters appear above the Match button. The first start needs a few minutes to read the 1,400 posts; the page shows the count going up. See [Live Internship List](#live-internship-list).

Python is only used to download the model, to fetch the internship lists and to run the checks. The engine itself is C++.

Found something wrong, or a match that makes no sense? [Open an issue](https://github.com/noorhusaan302-png/Resume-Matcher-Engine/issues). Feedback helps a lot.

---

A resume-to-job matcher that runs its own models on an inference engine written from scratch in **C++ and CUDA**. No PyTorch, no BLAS and no ML library at run time. It loads the original weights of **all-MiniLM-L6-v2** and **GPT-2**, runs them on the CPU or on an NVIDIA GPU with hand-written kernels, and scores each match with a small model that is **trained in this repo**.

No resume or job text is sent to a third-party AI API. The models run on your machine.

---

## What You Get

For each job, a fit score, the skills you have and lack, and every requirement with the resume line that answers it. An example, shortened:

```text
Software Engineering Intern                               63% fit
Acme Avionics                        11 of 19 requirements met

IN THE RESUME       Python  C++  Rust  Linux  Git  networking
NOT IN THE RESUME   signal processing  simulation  observability

 98%  Familiarity with Linux, concurrency, networking ...
      resume: "Backend & Systems: ... socket programming, Linux"
 73%  Expand automated unit and integration testing
      resume: "Verified with 18 integration tests against ..."
 41%  Develop embedded and real-time software
      nothing in the resume comes close
```

Under the resume box it also shows what it read: name, school, degree, projects, jobs and skills, so a bad PDF read is obvious before you trust a score.

---

## How It Works

In plain words: a librarian who has read a one-line summary of every line in your resume. When a job post says "experience with databases", the librarian finds the resume lines closest in meaning, even if the words differ ("stored orders in PostgreSQL"). A second, smaller model then decides whether that is close enough to count.

Before any of that, the job list is cut down to the posts worth a close look. Two quick searches do it. One looks for the resume's own words in each post, which is good at exact names like "C#". The other looks for posts that mean the same, which still works when the words differ. Their two rankings are merged, and only the top of the merged list is scored line by line.

```text
Resume (PDF / Word / image / text)            Job posts
        │                                         │
        ▼                                         ▼
┌──────────────────────────────────────────────────────────────┐
│ 1. Split into lines                                          │
│    └── Job lines are labelled required / preferred /         │
│        responsibility. Benefits, pay, dates and legal text   │
│        are set aside.                                        │
│                                                              │
│ 2. Embed every line (all-MiniLM-L6-v2, 384 numbers each)     │
│    ├── CPU: one line per thread                              │
│    ├── GPU: all lines padded and run as one batch            │
│    └── LRU cache on disk: nothing is embedded twice          │
│                                                              │
│ 3. Pick the candidate jobs, two ways                         │
│    ├── Keywords: BM25 word search over every job post        │
│    ├── Meaning: vector search, built-in or Qdrant            │
│    └── The two rankings are merged by rank. The top of       │
│        the merged list (usually 30 jobs) goes on.            │
│                                                              │
│ 4. Score each requirement                                    │
│    ├── Meaning: closest resume line, and the top three       │
│    ├── Skills: about 220 named tools checked word for word   │
│    └── A logistic regression trained here turns those into   │
│        the chance the requirement is met                     │
│                                                              │
│ 5. Optional, off by default: a reranker model                │
│    └── Reads each requirement with its closest resume lines  │
│                                                              │
│ 6. Rank the jobs                                             │
│    ├── Required lines count more than preferred ones         │
│    └── A required licence, certification or degree the       │
│        resume does not show, or too few years, cuts the fit  │
│                                                              │
│ 7. Optional: a language model reads the top three            │
│    └── A score and one sentence each; the ranking stays      │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
Web page  +  JSON API (OpenAI-style embeddings and completions)
```

Why both meaning and skills: an embedding knows "PostgreSQL" and "MySQL" are similar, which is exactly why it cannot tell you which one is missing. So named tools are also checked literally.

### The layers of a match

Each layer is slower and smarter than the one before, and sees fewer jobs.

| Layer | What it does | On by default |
| :--- | :--- | :--- |
| 1. Retrieval | Keywords (BM25) and meaning (vector votes), merged by rank | Yes |
| 2. Scoring | Requirement by requirement: meaning, about 220 named-skill checks, the trained scorer. Then two checks on the whole job: must-haves and years | Yes |
| 3. Reranker | A cross-encoder reads requirement and resume line together | No. Optional, `--reranker` |
| 4. Language model | A second opinion on the top few jobs | No. Optional, `--llm` |

How layer 1 works:

- **Meaning.** Each resume line asks the vector store for its 24 nearest job lines. The similarities are added up per job ("votes"). Jobs that keep showing up rank high.
- **Keywords.** A word index over the job posts, scored with BM25 (`bm25.cpp`, no library). One document per job: its title and its scored lines. Rare words count more, a repeated word counts less each time, and a long post does not win just by being long. Tech names stay whole, so "c" is a different word from "c++" and "c#".
- **Merge.** Reciprocal Rank Fusion: `1/(60 + rank by meaning) + 1/(60 + rank by keywords)`. Only the ranks are used, so the two kinds of score never have to be comparable. A job missing from one list gets nothing from it.
- **Cut.** The top `max(top_k * 3, 30)` of the merged list go on to scoring. Scoring itself did not change.

After the lines are scored, two checks look at the job as a whole (`src/matching/fit_rules.h`, no model):

- **Must-haves.** A required line that names a licence, a certification or a degree ("Active RN license", "Bachelor's degree in accounting"), or names something by its initials ("CDL-A", "two years of ICU experience"), is met only when the resume itself has it: the initials as written, the words they stand for ("Registered Nurse"), or the degree. A line that only sounds close does not count. Each one missing multiplies the fit by 0.65, or by 0.80 when the line has initials and no word like "license". At most two are counted.
- **Years.** The most years a required line asks for ("5+ years of ...") against the years the resume shows: what it says about itself ("six years of experience"), or else its dates of work. With a share g of the years missing, the fit is multiplied by 1 - 0.4 x sqrt(g). A student against "5+ years" keeps 60%, four years against five keeps 82%. More years than asked changes nothing. Years at school ("one year of education", "two years of undergraduate study") are not years of work and are left out.

No credential is known by name. A credential is recognised by the words any post puts around it ("license", "certified", "degree"), and what is looked for in the resume is taken from the post's own line. Wished-for and softened lines are left alone ("preferred", "or equivalent experience", "willing to obtain", "currently pursuing a degree"). The card lists a missing must-have first in its "missing keywords" row, and a years gap as "5 years (resume shows 2)". `--no-rules` switches both checks off.

Two details. The candidate's own name is taken out of the keyword search (the resume reader finds it), so a person called "Dana Driver" does not match truck-driver posts by surname. Only the first place the name stands, the header, is removed. And if the vector store cannot be reached, the match falls back to keyword-only candidates and says so in `warning`.

`--retrieve dense` gives back the old meaning-only behaviour. Its results were checked to be byte-identical to the previous version: 36 jobs, 9 resumes, `top_k` 10 and 3, built-in store and Qdrant, hand-tuned scoring.

---

## How Accurate Is It?

Measured, not guessed. The numbers in this section are from a Tesla T4 with the real model weights, unless a line says otherwise. The test set is small and the labels are one person's, so read the matching numbers as a sanity check, not a benchmark.

**The engine gives the same answers as PyTorch**

| Model | Check | Largest difference |
| :--- | :--- | :--- |
| MiniLM, CPU and GPU | 384 numbers per text, 66 texts, single and batched | 0.0000004 |
| GPT-2, CPU and GPU | 50,257 scores per step, and the same generated tokens | 0.0002 |
| Reranker | Relevance score for 7 text pairs | 0.00001 |

**The GPU is faster, on the same machine**

| | CPU, 1 thread | GPU | Speedup |
| :--- | :--- | :--- | :--- |
| MiniLM embeddings (texts/sec) | 15.6 | 672.8 | 43x |
| GPT-2 generation (tokens/sec) | 18.5 | 170.5 | 9.2x |

GPT-2's KV cache makes generation 24.8x faster than recomputing the context each step.

**Where the time of one match goes**

One resume of 24 lines against 400 saved job posts (8,000 lines), on the same Tesla T4 machine. Middle value of 10 matches, from `bench/bench_match.py`.

| Step | CPU (2 cores) | GPU |
| :--- | :--- | :--- |
| Embed the resume's lines | 968 ms | 21 ms |
| Search the 8,000 job vectors for candidates | 30 ms | 35 ms |
| Score the 30 candidate jobs line by line | 7 ms | 11 ms |
| **Total, a resume seen for the first time** | **1,006 ms** | **67 ms** |
| Total, the same resume again (lines come from the cache) | 49 ms | 49 ms |

Search and scoring run on the CPU in both builds, so their numbers are the same within noise. Once the model is on the GPU, search is the largest step.

This table was measured before the keyword search was added, so it has no row for it. The keyword step was measured later on a different machine (2-core CPU, same 400 posts): 1.8 ms. `bench/bench_match.py` now prints it as a "keywords" column.

The reranker stage, when turned on, adds 141 s to a first match on this machine: it reads 1,800 requirement-and-line pairs on two CPU cores. That cost, for no gain in accuracy, is the other reason it is off.

**Qdrant: one request per match instead of 24**

A match used to send Qdrant one HTTP request per resume line, 24 for a 24-line resume. Now all the lines go in one request (`POST /points/query/batch`). The built-in store has the same batch call and just loops inside it.

Measured with `bench/bench_match.py` and `QDRANT` set: 400 posts (8,000 lines), a 24-line resume, middle value of 10 matches. This was a 2-core CPU machine with Qdrant running on the same machine. It is not the T4 machine of the tables above.

| Search step, Qdrant | One request per line | One batched request |
| :--- | :--- | :--- |
| A resume seen before | 33.4 ms | 9.6 ms |
| A new resume | 44.9 ms | 11.6 ms |

That is about 3.5x to 4x. For comparison, the built-in store on that machine took 15.9 ms.

Checked against a real Qdrant 1.20.2: the batch gives the same hits as the loop (30 queries x 24 hits, 0 mismatches). The response's `store_calls` shows the change: 1 with Qdrant. The built-in store counts one per resume line.

Not tested: on older Qdrant servers the code falls back to `/points/search/batch`. That fallback is written, but only Qdrant 1.20.2 was available, so it has never run against an old server.

**The matching: trained beats hand-tuned**

237 requirement lines were labelled by hand as met (62) or not met (175), from four resumes against six job posts. The scorer is tested on job posts it never saw in training (hold one post out, train on the other five, repeat).

| | AUC | Lines on the right side of the 50% bar |
| :--- | :--- | :--- |
| Hand-tuned formula | 0.977 | 93.2% |
| Trained scorer, on held-out posts | 0.989 | 95.4% |

**It ranks different resumes differently**

| Resume | Best match | Everything else |
| :--- | :--- | :--- |
| Systems student | Four software internships, 59 to 66% | Marketing 6%, nursing 21% |
| Frontend developer | The two posts asking for JavaScript and React, 52% and 39% | C++ and Rust posts 25% and 23% |
| Marketing student | Marketing internship, 84% | Under 14% |
| Nursing student | Nursing externship, 97% | Under 5% |

**Does an independent judge agree with the scores? On the ranking, mostly. On the hard pairs, much less**

The numbers in this block are for the engine before the must-have and years checks. They are the "before" of the block after it, and `--no-rules` gives that engine again.

Everything above checks single lines, or uses labels that come from job families. This check asks a different question: across whole resumes and whole job posts, does the engine's fit score rise and fall with the opinion of a careful reader? The reader is Claude (`claude-sonnet-5-5`), asked through Anthropic's API. It gets one fixed rubric, the resume and the post, and answers with a score from 0 to 100 and up to five missing requirements. The engine never sees those answers. Run on 12 December 2026, CPU build, real MiniLM weights, trained scorer.

- **The set.** 1,504 pairs: 66 made-up resumes, each against about 23 of 134 made-up job posts. The 48 resumes and 120 posts of the recall bench, and 18 resumes and 14 posts written for this, which add students, juniors, a staff engineer and fits told in other words. For each resume, eight jobs were drawn from its own family, eight from a neighbouring family and eight from the rest (520, 456 and 528 pairs), with a fixed seed. The draw reads the family labels only, never a score.
- **How far two judges agree.** 400 of the pairs were also read by `claude-opus-5-5` and `claude-haiku-5-5`. On the 395 all three answered, two judges agree with each other at Spearman 0.96 to 0.98 and give the same word 88 to 90% of the time. The same judge reading 150 pairs twice differs by 1.1 points on average. That is the ceiling the engine is measured against.

| Measure, engine against the judge | Value |
| :--- | :--- |
| Spearman rank correlation, 1,504 pairs (95% interval) | 0.80 (0.78 to 0.82) |
| Kendall tau-b (95% interval) | 0.61 (0.59 to 0.63) |
| Spearman inside one resume's jobs, mean of 66 | 0.78 |
| Same word next to the score: weak / partial / fair / strong | 75% |
| Same word or the one next to it | 92% |
| nDCG@10 over a resume's jobs, the judge's scores as the truth (a random order: 0.44) | 0.91 (0.90 to 0.93) |
| The judge's five best jobs that are in the engine's first ten (a random order: 44%) | 92% (89 to 94%) |
| Engine's best job is the judge's best, 66 resumes | 59% |
| Engine's best job is in the judge's top three | 88% |
| Missing keywords the judge also lists (precision) | 52% of 7,594 |
| Judge's missing requirements the engine lists (recall) | 46% of 7,178 |
| Two judges against each other, same 395 pairs: Spearman / same word | 0.96 to 0.98 / 88 to 90% |
| Engine against each of the three judges, same 395 pairs: Spearman | 0.80 to 0.84 |

The intervals come from a bootstrap that draws whole resumes again.

| Engine against the judge, on | Pairs | Spearman (95% interval) | Same word | Mean difference, points |
| :--- | ---: | :--- | ---: | ---: |
| Jobs of the resume's own family | 520 | 0.66 (0.59 to 0.72) | 47% | 16.0 |
| Jobs of a neighbouring family | 456 | 0.54 (0.47 to 0.61) | 80% | 10.6 |
| Jobs of a far family | 528 | 0.51 (0.42 to 0.59) | 97% | 5.9 |
| Pairs where either side gives 35 or more | 515 | 0.40 (0.31 to 0.48) | 27% | 18.9 |

Where the words differ (rows: judge, columns: engine):

| judge \ engine | weak | partial | fair | strong |
| :--- | ---: | ---: | ---: | ---: |
| weak | 983 | 86 | 48 | 0 |
| partial | 52 | 33 | 22 | 13 |
| fair | 42 | 40 | 50 | 18 |
| strong | 5 | 9 | 48 | 55 |

What the engine's score means, in ten equal groups of pairs:

| Engine score | Judge's mean score | Judge says fair or better |
| :--- | ---: | ---: |
| 0 to 18 (five groups) | 4 to 13 | 0 to 2% |
| 19 to 24 | 20 | 5% |
| 24 to 32 | 28 | 17% |
| 32 to 45 | 36 | 27% |
| 45 to 60 | 45 | 43% |
| 60 to 98 | 69 | 81% |

How to read it:

- **It is good at the order of a resume's jobs.** The judge's best jobs are nearly always in the engine's first ten, and on average the two scores are close in every tenth of the scale. This is the use the page is built for.
- **It is weak at telling plausible jobs apart.** Once the obvious mismatches are set aside (either side gives 35 or more) Spearman is 0.40 and the word agrees 27% of the time. 983 of the 1,121 agreements on the word are pairs both call weak.
- **"Strong match" is not a reliable word.** The judge calls 117 pairs strong and the engine has 55 of them; the engine calls 86 strong and the judge agrees on 55. No pair the judge calls weak is called strong by the engine. At the fair bar (50%) 171 pairs are shared, of the engine's 254 and the judge's 267.
- **The engine is far under the ceiling.** Two language models agree with each other at 0.96 to 0.98; the engine agrees with any of them at 0.80 to 0.84.
- **Where the largest gaps come from.** The 30 largest were read by hand ([the list](../eval/results/disagreements_claude-sonnet-5-5_large.md)). 10: a must-have is missing (no CDL, an LPN for an RN post) and nearby wording was scored as met. 9: a real fit told in other words, or one that carries over to an entry-level job, was missed. 6: years, seniority or level were ignored (two years against "five years and supervision", an experienced nurse against a new-graduate residency). 3: the judge looks too generous. 1: a skill listed once counted as experience. 1 other. 24 of the 30 are warehouse, driver, nursing and accounting resumes, which are 328 of the pairs: the skills list is a software list.
- **The missing-keyword numbers are a floor.** The two lists are compared as strings, so "Postgres" and "relational database" do not count as the same.

**The first, smaller run.** 96 pairs (12 resumes, 8 jobs each), two thirds of them written to be poor fits: Spearman 0.84 (0.75 to 0.90), same word 84%, best job the judge's best for 10 of 12 resumes. The larger set is the one to go by. On it the overall correlation is a little lower (0.80), the word agrees less often (75%), the best job matches less often (59%, with 23 jobs to choose from and not 8), and "strong" holds up much worse (55 of 86, against 8 of 10). The small run's 44% precision and 70% recall on missing keywords were with 16 jobs loaded, where the engine's rule that a second company has to say a phrase is off; with 134 jobs it is on, and the numbers are 52% and 46%.

```bash
export ANTHROPIC_API_KEY=...
make eval          # the 96 pairs
make eval_large    # the 1,504 pairs; eval/README.md has the two extra judges
make eval_mock     # the same steps with a stand-in judge and no key: tests the scripts, measures nothing
```

Every answer is cached in `eval/cache/`, so running these again asks nothing and costs nothing. All of it cost about $11.70: $0.50 for the small run, $7.18 for the judge on the large set, $3.87 for Opus and $0.12 for Haiku on 400 pairs. The current API refuses a temperature setting, so the judge cannot be pinned to 0; reading pairs twice is how its steadiness was measured.

A language model is a second opinion, not a hiring manager, and three models that agree with each other can share the same blind spots. The texts are made up, and nothing here was checked against real hiring. Only these made-up texts are sent to the API, and only by this check; the engine itself still sends nothing anywhere. The method and its limits are in [eval/README.md](../eval/README.md).

**After that check: must-haves and years. Tested on resumes the rules never saw**

The list of the 30 largest gaps pointed at three things a line-by-line score cannot see: a must-have that is missing while a nearby line sounds like it, years and level, and a skill that is listed but never used. The first two became the checks described under [How It Works](#how-it-works). The third is now read and reported (`skills_listed_only`) but not scored, because scoring it made agreement worse (see the dropped ideas below).

How it was tested, in two sentences. Before any code was changed, the 66 resumes were cut in two with a fixed seed, 34 for tuning and 32 held out, 752 pairs each, and every rule and every constant was chosen on the tuning half only. The held-out half was scored once, with the engine frozen, and that one look is the table below; [eval/IMPROVEMENT_PROTOCOL.md](../eval/IMPROVEMENT_PROTOCOL.md) has the rules of the test as written beforehand, everything that was tried, and every look at the held-out half.

Same judge, same cached answers (nothing was asked again). The primary measure is Spearman on the non-trivial pairs: the judge, or the engine as it was before, gives 35 or more. That set was fixed first, so both engines are measured on the same pairs (267 held out, 248 tuning).

| Measure, engine against the judge | Held out, before | Held out, after | Held out, after - before (95% interval) | Tuning, before | Tuning, after |
| :--- | ---: | ---: | :--- | ---: | ---: |
| Spearman, non-trivial pairs (primary) | 0.378 | 0.497 | +0.119 (0.052 to 0.183) | 0.415 | 0.544 |
| Spearman, all 752 pairs | 0.793 | 0.830 | +0.037 (0.028 to 0.046) | 0.806 | 0.843 |
| Spearman inside one resume's jobs | 0.778 | 0.822 | +0.045 (0.029 to 0.060) | 0.783 | 0.817 |
| Same word next to the score | 72.7% | 76.3% | +3.6 points (1.4 to 6.2) | 76.3% | 80.1% |
| "Strong" (70+) is right: precision | 66.7% | 78.8% | +12.1 points (4.2 to 21.5) | 62.0% | 67.4% |
| Strong fits that are found: recall | 36.9% | 40.0% | +3.1 points (0.0 to 8.1) | 59.6% | 55.8% |
| nDCG@10 over a resume's jobs | 0.903 | 0.924 | +0.020 (0.010 to 0.032) | 0.923 | 0.931 |
| Engine's best job is the judge's best | 56.2% | 53.1% | -3.1 points (-9.4 to 0.0) | 61.8% | 67.6% |
| Engine's best job is in the judge's top three | 87.5% | 87.5% | 0.0 points (-9.4 to 9.4) | 88.2% | 91.2% |
| Mean difference between the two scores, points | 11.2 | 9.7 | -1.5 (-2.1 to -0.9) | 10.5 | 8.9 |

The held-out columns are the result. The tuning columns are optimistic, since the rules were chosen on those resumes; they are shown so the two can be compared. The intervals are from a paired bootstrap: whole resumes drawn again 2,000 times, both engines measured on each draw.

All 66 resumes together, which is half tuning: Spearman 0.80 to 0.84, on the non-trivial pairs 0.40 to 0.52, same word 75% to 78%, nDCG@10 0.91 to 0.93, best job the judge's best 59% to 61%. The engine now calls 76 pairs strong and the judge agrees on 55 (72%); before it was 86 and the same 55 (64%).

How to read it:

- **The gain holds on resumes the rules never saw**, and is about the size of the gain on the tuning half (+0.12 against +0.13). Its interval does not reach zero.
- **It is a modest gain.** 0.50 on the plausible pairs is still far under two judges against each other (0.96 to 0.98), and with 32 held-out resumes the interval of the value itself is wide (0.38 to 0.61).
- **"Strong" is more often right, not more often found.** The checks only take points away. They cannot find a strong fit that the line-by-line score missed.
- **The best job did not change in a way that can be told from chance**: one resume fewer of 32 on the held-out half, two more of 34 on the tuning half.
- **Where it helps.** Of the 30 largest gaps of the old engine, the ten with a missing must-have all moved towards the judge, and their mean gap went from 45 to 22 points. The nine fits told in other words did not move ([the list, before and after](../eval/results/disagreements_claude-sonnet-5-5_large_v2.md)).
- **Other judges.** On the 395 pairs all three judges read, the engine agrees with each at Spearman 0.85 to 0.87, up from 0.80 to 0.84. Split by half that is about 200 pairs each: agreement over all pairs and the mean difference improve significantly with `claude-opus-5-5` and `claude-haiku-5-5` too, on both halves. On their 61 to 66 non-trivial held-out pairs the primary measure goes the same way but is not significant by itself (+0.06 and +0.07, intervals from -0.10 to +0.24).
- **A stricter check.** Every resume meets job posts from the whole set, so the posts could not be held out with the resumes. They were cut in two as well. Held-out resumes against held-out posts only (379 pairs): 0.268 to 0.397 on the primary measure, +0.129 (0.049 to 0.226).
- **The recall bench moved slightly the other way.** Its first cut is unchanged, since retrieval was not touched. After scoring, with labels by job family: recall@10 0.698 before and after, nDCG@10 0.843 to 0.835 (paired interval of the change: -0.027 to +0.013), reciprocal rank of the first strong fit 0.937 to 0.927. The family labels call a senior post a full fit for a two-year resume of the same track, and that is what the years check marks down: of the 29 same-track pairs on the tuning half that the checks moved, 18 moved towards the judge.
- **With `--no-rules` the engine gives the old scores again**: all 1,504 rows of the published file, identical in every field.

What is still weak:

- **A fit told in other words is still missed.** That was 9 of the 30 largest gaps and none of the checks touches it. In 24 of the new engine's 30 largest gaps the engine is the lower of the two.
- **Years are years of any work.** Five years as a delivery driver count as five years for "five years of forklift operation".
- **Over-qualified is not marked down.** An experienced nurse against a residency for new graduates scores as before. On the tuning half the judge did not mark such pairs down on average, so no rule was written.
- **Level words in titles are not read.** Every post titled senior or staff in the set also states its years, so a title rule changed no score and could not be tested.
- **Some cuts are wrong.** A list that happens to hold initials ("subnets, routing, DNS and load balancers") is read as asking for them. So is a line that offers a certification as one way of several. These were seen after the held-out look and left as they are; changing them then would have been tuning on the result.
- **The skills list is still a software list.** The checks help non-software posts only where a licence, a certification, a degree or years are at stake.
- **The same limits as before**: one family of judges, made-up texts, nothing checked against real hiring. 32 held-out resumes is a small number.

```bash
python eval/split.py                      # writes the same cut again (eval/data/split_large.json)
python eval/run_engine.py large v2        # this engine's scores: eval/results/engine_scores_large_v2.jsonl
python eval/halves.py --half tuning  --after eval/results/engine_scores_large_v2.jsonl
python eval/halves.py --half heldout --after eval/results/engine_scores_large_v2.jsonl --note "why"   # every run on this half is logged
python eval/metrics.py --set large --run v2   # the full tables for this engine: results_claude-sonnet-5-5_large_v2.md
ENGINE_FLAGS=--no-rules python eval/run_engine.py large norules   # the old scores again
```

**Six ideas that were tested and dropped**

| Idea | Result | Verdict |
| :--- | :--- | :--- |
| A cross-encoder reranker reads each requirement together with its three closest resume lines | AUC 0.887 on its own, against 0.974 for the embedding. Adding it to the scorer: 0.987 against 0.989 | Off by default. It was trained on web search questions, not resumes |
| GPT-2 as a second opinion: does the resume line make the requirement more likely? | AUC 0.67 | Dropped |
| GPT-2 flags garbled text from image uploads | Caught 43% of lightly garbled lines; a check with no model caught 26% | Not worth loading a 500 MB model |
| Best-hit votes: a resume line counts each job once (its best hit) instead of adding up all its hits | Recall@30 on the recall bench below: meaning-only 0.925 against 0.940, hybrid 0.933 against 0.935 | No gain, removed |
| A skill that is only in the skills list counts less than one shown in a line of work | Spearman on the non-trivial pairs of the tuning half, nothing else changed: 0.415 at full credit, 0.402 at 0.8 of it, 0.387 at 0.6, 0.343 at none | Read and reported (`skills_listed_only`), not scored |
| A line with no named skill is scaled by the share of its rarer words that the resume has | A prototype on the tuning half: non-trivial Spearman 0.415 to about 0.47, but the recall of "strong" fell from 60% to 31% and the best job was right less often (62% to 53%) | Dropped: it marks down every fit told in other words |

The reranker still runs and still matches PyTorch. It is optional and off by default; `--reranker` turns it on.

**Qdrant**

Tested against a real Qdrant 1.20.2 server with 48 jobs (608 vectors). Same ranking as the built-in search, deleting a job removed exactly that job's vectors, and the full server test suite passed with Qdrant as the store.

---

## Does the First Cut Find the Right Jobs?

The first cut (step 3 above) decides which jobs get scored at all. A job it drops can never be shown. So it was measured on its own, with `bench/bench_recall.py`.

These numbers are about quality, not speed. They came from a run on a Colab CPU machine, not the T4, and they do not depend on the hardware. Real MiniLM weights, built-in store, trained scorer. Every number is the mean over 48 resumes.

**The data**

120 made-up job posts and 48 made-up resumes, written for this test. No real people or companies. They are in `bench/`.

- 12 families, 2 tracks each, 5 posts per track. For example backend (java, pygo), frontend (react, vue), nursing (hospital, homecare). The full list is in [bench/README.md](../bench/README.md).
- Four of the families are not software jobs: warehouse, driver, nursing, accounting. These are the kind of roles a staffing agency fills.
- Each track has 2 resumes. A "plain" one uses the field's usual vocabulary. A "hard" one is the same real fit described in other words: outcomes instead of buzzwords, or a career changer. That makes 24 plain and 24 hard.
- Traps on purpose: "driver" means truck driver in one family and Linux device driver in another; Java against JavaScript; data pipelines against CI/CD pipelines; and five resumes belong to people whose surname is a job word (Driver, Cook, Packer).

**The labels**

The labels come from the families. Nobody read the results to make them, and they do not come from real hiring. For a resume, the 5 posts of its own track are a strong fit, the 5 posts of the other track in its family are a partial fit, and the other 110 are no fit.

**What is measured**

- **Recall@K of the first cut.** Of the resume's fitting jobs, the share that is among the first K candidates, for K = 10, 30 and 50. "Any fit" counts all 10 fitting jobs, "strong fit" counts the 5 strong ones. The engine normally sends 30 candidates on to scoring, so recall@30 is the number that says how much the cut loses.
- **End to end.** The top 10 after scoring: recall@10 for any fit, nDCG@10 (a score that also rewards putting strong fits higher), and MRR (one divided by the position of the first strong fit).

**The first cut**

| Retrieve | any@10 | any@30 | any@50 | strong@10 | strong@30 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Keyword only | 0.642 | 0.854 | 0.925 | 0.883 | 0.967 |
| Dense only (what the engine did before) | 0.710 | 0.940 | 0.977 | 0.904 | 0.996 |
| Hybrid 1:1 (the default now) | 0.700 | 0.935 | 0.979 | 0.938 | 0.987 |
| Hybrid, dense 2 : keyword 1 | 0.719 | 0.954 | 0.979 | 0.938 | 0.996 |
| Hybrid, dense 3 : keyword 1 | 0.725 | 0.952 | 0.979 | 0.933 | 0.996 |
| Hybrid, dense 1 : keyword 2 | 0.685 | 0.917 | 0.971 | 0.925 | 0.983 |
| Hybrid, dense 1 : keyword 3 | 0.677 | 0.898 | 0.960 | 0.917 | 0.979 |

"Dense" is the meaning search.

**Plain against hard resumes (first cut)**

| Retrieve | any@30 plain | any@30 hard | strong@10 plain | strong@10 hard |
| :--- | :--- | :--- | :--- | :--- |
| Keyword | 0.938 | 0.771 | 0.992 | 0.775 |
| Dense | 0.979 | 0.900 | 0.975 | 0.833 |
| Hybrid | 0.983 | 0.887 | 0.992 | 0.883 |

Software against non-software families, any@30: keyword 0.800 / 0.963, dense 0.919 / 0.981, hybrid 0.906 / 0.994.

**End to end (top 10 after scoring, the usual 30 candidates)**

| | recall@10 | nDCG@10 | MRR of the first strong fit |
| :--- | :--- | :--- | :--- |
| All 48 resumes | 0.70 | 0.84 | 0.94 |
| Plain resumes | 0.78 | 0.92 | 1.00 |
| Hard resumes | 0.62 | 0.77 | 0.87 |

The first row is the same for keyword, dense and hybrid: recall@10 between 0.696 and 0.704, nDCG between 0.843 and 0.846. Scoring every one of the 120 jobs with no cut at all gives 0.698 / 0.842 / 0.937.

These tables are from before the must-have and years checks. The first cut does not depend on them. End to end, hybrid, on a 2-core CPU machine on 13 December 2026: 0.698 / 0.843 / 0.937 with `--no-rules` and 0.698 / 0.835 / 0.927 with the checks. That is within the noise of 48 resumes, but it leans down, and the reason is in the labels: they count a senior post as a full fit for a two-year resume of the same track. [How Accurate Is It?](#how-accurate-is-it) has the comparison with a judge who reads the years.

**How to read it**

- **Keywords alone lose the most on hard resumes** (any@30 0.771 against 0.900 for dense). A resume that describes the work in other words shares few words with the post. Meaning is what finds those.
- **Hybrid is best at the very top for strong fits**: strong@10 0.938 against 0.904 for dense and 0.883 for keyword. On hard resumes 0.883 against 0.833 and 0.775. Exact words help rank the closest posts first.
- **At recall@30, dense and hybrid are the same within noise** (0.940 against 0.935).
- **The weights 1:1, 2:1 and 3:1 cannot be told apart** on 48 resumes. The differences are 1 to 2 points. Leaning toward keywords (1:2, 1:3) is worse (any@30 0.917 and 0.898). The default stays 1:1. It was not tuned on this set.
- **The final top 10 does not change with the retrieval method**, not even when nothing is cut. With only 120 jobs and 30 candidates, the cut loses little. What limits the top 10 now is the scoring stage, not retrieval. Retrieval matters more as the job list grows, because the cut gets harsher.
- **Many "misses" are neighbouring families.** A Java backend resume gets Kafka streaming and DevOps posts in its top 10. The labels count those as wrong; a person reading them might not. So 0.70 is a strict number.

**Limits of this test**

- 48 resumes is small. One or two points is noise.
- The texts are made up.
- The labels are by family, not by who was actually hired.
- Nothing was tuned on it, and tuning on it would only fit this set.

Speed on the same run (resume already in the cache, 120 jobs): keyword 5.0 ms, dense 7.5 ms, hybrid 8.1 ms per match.

**Run it**

```bash
python bench/bench_recall.py --weights "3:1,1:3" --score-all
```

It needs `minilm.bin`, starts its own engine, and uses only Python's standard library. About a minute the first time on a laptop, seconds after that thanks to the embedding cache. `--qdrant URL` keeps the vectors in Qdrant. `--out file.json` writes every number.

---

## Run It on a GPU

Needs an NVIDIA GPU and the CUDA toolkit.

```bash
make engine_cuda
./engine_cuda --serve --gpu
./engine_cuda --bench-embed --gpu                   # CPU against GPU
python scripts/verify_minilm.py --bin ./engine_cuda --gpu   # checks, on the GPU
```

No GPU? `make engine_emu` builds the same kernels as plain CPU loops, so their logic can still be tested. It is slow and is not a benchmark.

## Use Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
./engine --serve --qdrant http://127.0.0.1:6333
```

Qdrant holds the vectors for the meaning search. The keyword index stays in the engine's memory; Qdrant's sparse vectors are not used.

## Bulk Uploads

Add hundreds of job posts, or match hundreds of resumes, in one request. The request is answered at once with an id; the work happens in the background and you ask how it is going.

```bash
curl http://127.0.0.1:8080/v1/bulk/jobs -H "Content-Type: application/json" \
  -d '{"jobs": [{"title": "Backend Intern", "company": "Acme",
                 "text": "Requirements\n- Python\n- SQL"}, ...]}'
# {"id": "3f9a1c2b7d10", "total": 200,
#  "status": "/v1/bulk/3f9a1c2b7d10"}

curl http://127.0.0.1:8080/v1/bulk/3f9a1c2b7d10
# {"state": "running", "total": 200, "done": 131, "failed": 1,
#  "retrying": 2, "failed_items": [...]}
```

What keeps an item from being lost or done twice:

| | How |
| :--- | :--- |
| **Written down first** | The whole batch goes to a file in `bulk/` before any of it runs, and each finished item is added to that file. After a crash or restart the file is read back and the unfinished items go into the line again |
| **Ids from content** | An item's id is a hash of its text. The same item twice in a batch runs once, and sending the same batch again returns the batch that already exists |
| **Retries with a growing wait** | If the vector store refuses a write, the item is tried again after 1 s, then 2 s, then 4 s. An item that is wrong in itself (no text) is not retried |
| **Failed list** | An item that used up its tries is kept with the reason. `POST /v1/bulk/{id}/retry` sends the failed ones round again once the cause is fixed |

Tested by killing the server with `kill -9` in the middle of a 60-post batch: after a restart it finished the rest, and all 60 posts were in the job list exactly once. With the store made to refuse writes (`--fail-store N`), every post still went in after retries.

The same tests pass with Qdrant 1.20.2 as the store. Killing Qdrant itself in the middle of a 120-post batch put 59 posts into retry ("cannot connect"); when Qdrant came back 1.6 s later all 120 finished with none failed, and Qdrant held exactly the 600 vectors those posts should have.

Bulk speed, measured on a Tesla T4 with `bench/bench_bulk.py`: 300 posts that had never been seen (6,000 lines, nothing from the cache) in one request.

| | Answered in | Finished in | Lines per second |
| :--- | :--- | :--- | :--- |
| CPU (2 cores) | 0.02 s | 273 s | 22 |
| GPU | 0.02 s | 6.4 s | 940 |

The bulk tests also pass on the GPU build, including the `kill -9` restart.

Bulk is not faster per item than single requests on the same machine: on a 2-core CPU, 100 short posts took 2.5 s as one batch and 2.3 s as 100 requests. What changes is that the request returns in milliseconds instead of holding a connection open, and nothing is lost if something fails part way.

### Bulk upload on the page

The two bulk actions sit at the bottom of the boxes they belong to: "Match many resumes" under the resume box, "Add many job posts" under the jobs box.

- **Match many resumes.** Pick many PDF or .txt files at once, or one .json file that is a list of `{name, resume}`.
- **Add many job posts.** One .json file that is a list of `{title, company, url, text}`, or many .txt files (the file name becomes the title).
- **Progress.** Each batch gets a card with a progress bar. The page asks `GET /v1/bulk/{id}` once a second and shows done, retrying and failed, and a clear finished state.
- **Failures.** A failed list with each item's reason, and a "Retry failed" button (`POST /v1/bulk/{id}/retry`).
- **Results.** When a resume batch finishes: a table of resume, best job and fit %, and each row opens to show its top jobs. When a job batch finishes, the job list refreshes.
- **Reload.** A batch that is still running is picked up again after the page is reloaded.
- **Limits.** The 500-item and 8 MB limits are checked in the page before sending, with a plain message.

Checked by `tests/check_bulk_page.py`, which drives the real page in a browser (Python Playwright) against a real server: 28 checks in the normal run, and 9 in the failures run (`--failures`, with the server started with `--fail-store 6 --bulk-tries 2 --bulk-backoff-ms 3000`).

Not verified: PDF files in bulk (only .txt and .json were run), the "server unreachable" message, and the 8 MB message.

---

## Live Internship List

Instead of pasting job posts, the engine can be kept full of the internships that are open right now. A script reads two public lists on GitHub, fetches each role's description, and loads the result. On the page a line appears above the Match button with the count, when the list was last read, and filters.

**Powered by** the lists kept by [SimplifyJobs](https://github.com/SimplifyJobs/Summer2027-Internships) and [vanshb03](https://github.com/vanshb03/Summer2027-Internships). This project only reads them. The lists are their work, and the page links to both.

```bash
./engine --serve --live
```

That is all a person runs. The jobs are already in the engine when somebody presses Match:

- **The slow part happens somewhere else, on a timer.** Fetching 1,400 job descriptions takes about an hour, because every job site is asked politely. A GitHub Actions workflow (`.github/workflows/fetch-jobs.yml`) does that every 6 hours and publishes the finished list on the repo's `live-jobs` branch.
- **The engine only downloads the finished list.** With `--live` the server starts a small helper next to itself (`tools/fetch_jobs.py --ready`). It takes the published list in one download, loads it, and looks again every 6 hours (`--live-every 2h` changes that). The helper stops when the server stops.
- **A match never waits for a fetch.** The server answers from what is loaded. While a new list is being loaded, matches use the jobs that are already there, and the page's count updates by itself.
- **It keeps what it has.** The engine saves its jobs and their embeddings, so a restart does not load the same list again. If the published list cannot be had or is over a day old, the helper builds the list itself, the slow way.

**Reading the lists itself.** `./engine --serve --live --live-source lists --live-every 1h` makes the engine read the lists itself. (The online copy does not: on 512 MB of memory, with about 1,600 jobs, the engine and the reading together ran out of memory, so it takes the ready-made list instead.) The helper reads both lists every hour and fetches the description of each role it has not seen (descriptions are kept, so after the first run an hour's check asks only the new roles' sites). The ready-made list is its backup, in three ways: an empty engine gets it at once so people can match while the first run reads every page, a run that cannot read either list loads it instead, and a role whose page this run could not read takes its description from it. Its descriptions are also put into the description cache first, so the first run in a new place asks about a third of the sites (464 of 1,569 roles on 15 December 2026).

**Memory.** The online copy has 512 MB, and it ran out four times in one day (16 December 2026), each time when the list was loaded again. Two things were wrong. Each line's embedding was in memory three times: in the embedding cache, in the job, and in the vector store. And a job that was already loaded was built again from nothing when the list came round, so for a moment there were two of everything, and the memory the old copy gave up stayed with the process. Now an embedding is held once and the three places share it, a job whose title, company and text are already here is left alone (only its facts, such as the location, are updated), and after a batch the freed memory goes back to the system. With about 1,480 jobs the engine went from 370 MB to 237 MB after loading, and from 561 MB to 281 MB after the list was loaded a second time. The match results did not change: 18 matches of six resumes, 900 jobs in all, came out the same to the last digit before and after. `tests/test_memory.py` checks it.

**Keeping it across a restart.** `--state DIR` puts the jobs, the embedding cache, the bulk batches, the fetched list and the descriptions in one folder. On Render that folder is a disk mounted at `/var/data`, so a restart or a deploy has every job back at once. A new folder starts from the image's `embed_cache.bin`.

Without `--live`, the same things can be run by hand:

```bash
python tools/fetch_jobs.py --ready --push http://127.0.0.1:8080     # take the published list (seconds)
python tools/fetch_jobs.py --push http://127.0.0.1:8080             # build the list here (about an hour)
python tools/fetch_jobs.py --push http://127.0.0.1:8080 --every 6h  # ...and keep doing it
```

What building the list does (the workflow, or a run by hand):

1. **Reads both lists.** Each list keeps a `listings.json` next to its README. That file is read first, and the README table is the fallback if the file cannot be read. Closed roles, hidden roles and other terms (last summer, fall, winter) are dropped.
2. **Merges them.** A role that is on both lists is kept once and credited to both. Two records are the same role when they link to the same posting, or when the company and title are the same and they share a city. "NYC" and "New York, NY" count as one city.
3. **Fetches each description.** The lists only hold a link. Most links point at a hiring system that has its own public feed, and the feed is asked instead of scraping the page: Greenhouse, Lever, Ashby, Workday, Oracle and SmartRecruiters. For any other site the page's `JobPosting` data is read (the block career sites put there for search engines). `--browser` adds a headless browser as a last try, for sites that only show the post after their scripts ran; the scheduled run uses it, for at most 40 minutes a run. What the browser brings back is only kept when it reads like the post: not a bot check or a "no longer available" page, and it has to name the job's title. vanshb03's links are short links, so they are followed first.
4. **Keeps what it could not fetch.** A role with no description is still loaded and scored on its title alone. The page marks it "description not available", shows its score as "from the title only" instead of counting requirements, and ranks it after every role that has a real description.
5. **Says when a description is only a scrap.** Some pages give up their intro paragraph and nothing else. A post with no qualifications section and fewer than 8 lines to score is marked "description incomplete", shows "from N lines of the post" where the requirement count would be, and ranks between the full descriptions and the title-only ones. 37 of the 956 described roles of 6 December 2026 are like that, most of them research internships at Meta and Microsoft.
5. **Loads the engine** through the bulk route, then removes the listed jobs this run did not bring, because they left the lists. Jobs you added by hand are never touched. A run that could not read either list, or whose jobs were mostly refused, removes nothing.

A description is fetched once and kept in `data/live_cache/`, so the next run only asks for new roles. Requests to one site are spaced a second apart, and a failed fetch is tried again after three days.

**Filters.** They are sent with the match, and the engine leaves hidden jobs out before it picks candidates, so a hidden job can never take a place from one you can apply to.

| On the page | In `POST /v1/match` |
| :--- | :--- |
| Posted within 48 hours, 7 days, 30 days | `"posted_within_hours": 48` |
| Kind of role | `"category": "software"` (or a list): `software`, `ai`, `hardware`, `quant`, `product`, `other` |
| Minimum match | `"min_fit": 0.7` |
| Hide roles that do not sponsor | `"hide_no_sponsorship": true` |
| Hide U.S. citizen only roles | `"hide_citizen_only": true` |
| Hide roles with no full description (title only, or incomplete) | `"hide_title_only": true` |
| Hide roles I marked applied | `"exclude": ["job id", ...]` |
| Location: United States, Canada, remote | `"location": "us"` (`us`, `canada`, `remote`) |
| I am a freshman, sophomore, junior, senior, grad student | `"level": "sophomore"` |
| I graduate (a month) | `"graduating": 202812` |
| Company: startups and small, mid-size, large | `"company_size": "startup"` (`startup`, `mid`, `big`) |

**Where those last four come from.** `tools/job_facts.py` reads them from each post when the list is built or loaded; nothing is looked up anywhere.

- **Location** is the list's own location text. A role with several places counts for each of their countries. A role with no place is hidden when this filter is on.
- **Class year** is what the post names: "sophomores, juniors and seniors", "junior standing", "sophomore or higher". "Rising juniors" are counted as this year's sophomores, because the filter asks what you are now. "Senior engineers" and "Junior Developer" are job ranks and are not counted. A post that only names a master's or PhD is for grad students. A degree level in the title wins over the text: "(MS/PhD)", "PhD Intern", "MBA Intern", "Undergraduate ... Intern", and "Research Scientist Intern", which was a doctoral role wherever it appeared. Some sites only put it in the link, so the link is read too. A post that names no year is shown to everyone.
- **Graduation** is the window the post states after words like "graduating" or "graduation date": "between December 2027 and May 2028", "May 2028 or later", "by June 2028", "in 2028". A post that states none is shown to everyone.
- **Company size is an estimate**, and the page says so. In order: a built-in list of well-known large employers; what the post says about the company (a headcount, "Fortune 500", a stock ticker, "Series B"); and last the hiring system behind the link, because small companies and large ones buy different ones. It will be wrong for some companies.

On the real list of 6 December 2026 (1,401 roles): 1,256 had a place in the United States, 106 in Canada, 64 were remote; 451 named class years or a degree level; 161 stated a graduation window; the size estimate came out as 961 large, 249 mid-size, 182 startups or small and 9 unknown.

The answer says how many jobs the filters hid (`jobs_hidden`) and how many were under the minimum (`below_min_fit`).

**Your own jobs come first.** A job you add yourself (pasted or uploaded) is matched apart from the listed ones and shown above them in its own group, and the list filters do not apply to it. Otherwise it would sink among a thousand listed roles. The page does this with two requests: `"jobs_from": "own"` and `"jobs_from": "lists"`.

**What a score is made of, and what it is missing.** Three things were wrong with the numbers on real postings, found by running the engine's own line splitter over all 1,401 roles of 6 December 2026:

- **Filler was scored as requirements.** "This posting is for an existing vacancy", pay and benefits notices, export-control and equal-opportunity paragraphs, "What we need to see:", mission statements, how to apply. About 13% of all scored lines were of this kind (2,553 of 19,896). They counted as requirements nobody meets and pulled every score of those companies down. They are now recognised and left out; so is a line that says something is *not* required.
- **A score under 100% did not say why.** The "missing keywords" row only knew named skills (Docker, AWS). A job that asks for "threat modeling" or "production-ready code" showed 54% with nothing next to it. Now, for each requirement that was not met and names no skill, the card shows the phrases of it the resume does not have, at most six, taken from the qualifications and responsibilities sections. When the resume has every word and a line still matched poorly, the row reads "weakest on".
- **Some named keywords were wrong.** "Networking events" counted as networking, "security clearance" as security, "Adobe Analytics" as Adobe Creative Suite, "statistical inference" as inference, a "compiler" mentioned in passing as compilers, "GitHub Copilot" as Git. Those are fixed. PyTorch or LLM work on a resume now covers "deep learning", and Data Structures covers "algorithms".

The derived phrases are picked by rules, not by a model: a run of content words that ends at a verb, a small word or a comma, ranked by how few postings use them. They are right most of the time and odd some of the time.

**Which phrases count as a keyword.** Clicking through the page with the real list showed what the rules above let in: "festivities", "permitted", "paste resume", "English", and "networking concepts" listed as missing next to "networking" listed as present. Four rules were added, all of them read off the 19,528 phrases the 1,288 described roles of 8 December 2026 produce:

- **A second company has to say it.** 16,498 of those phrases are used by one company only. That is where the junk is ("forward deployment playbook", "monthly festivities"), so with 50 or more jobs saved a phrase is shown only when a second company also uses it. The table is rebuilt on the first match after the job list changes, which takes about half a second for 1,400 jobs. When that leaves a job with fewer than three keywords, the wording of its own qualifications is let back in, because a low score with nothing next to it is worse.
- **A single word has to be a name or a field.** "Tableau", "UART" and "cryptography" pass. An ordinary word that happens to open a list item with a capital ("Back", "Culture") does not: the postings also write it in lower case, and that is how it is told apart from a name.
- **A phrase around a named skill is left out.** The skill is already on the card, as present or as missing.
- **A post with no headings is read too.** Its lines used to be skipped, which put 18% next to one keyword. They now give one phrase each, under the two-company rule.

About 310 more words (hiring, law, pay, school, places, and vague ones like "complex" and "feedback") can no longer be part of a keyword, and about 70 more sentence patterns are filler (application widgets, recruiter notes, text-message consent). How often the row is right has not been measured; it was checked by reading the rows of about 600 jobs.

**The word next to a score.** "Strong match" used to start at 50%, so a job that met 3 of 6 requirements was called strong. It now starts at 70%. From 50% the card says "Fair match", from 35% "Partial match", below that "Weak match".

These changes alter which lines are scored, so the quality numbers above (recall, the scorer's AUC, the RAG comparison) were measured before them and have not been re-measured.

**Mark applied.** Every listed job has an Apply button and a "Mark applied" button. The marks are kept in the visitor's own browser (`localStorage`), so there is no account and nothing about them is stored on the server. That also means they do not follow you to another browser or device.

**The published list.** The workflow puts `data/live_jobs.json` on the `live-jobs` branch as one commit, replaced each run, so the repository does not grow. Its first run on GitHub took 60 minutes and published 1,409 jobs, 965 of them with a description. `--live` and `--ready` read that file; `--ready-url` points them at another copy.

**What a real run looked like.** Measured on 6 December 2026 on a Colab machine (Tesla T4, 2-core CPU), against the real lists and the real hiring sites.

| | |
| :--- | :--- |
| Open Summer 2027 roles, SimplifyJobs / vanshb03 | 3,713 / 2,167 |
| After merging (on both lists) | 4,355 (1,526) |
| Posted in the last 30 days | 1,488 roles, which became 1,410 jobs once the same post in several cities was joined |
| Jobs with a fetched description | 1,040 of 1,410 (74%) |
| Where the descriptions came from | Workday 357, the page's `JobPosting` data 292, Greenhouse 166, Oracle 85, Ashby 84, Lever 57, SmartRecruiters 38 |
| Title only | 370. The biggest groups: Workday 88, UltiPro 33, BambooHR 32, iCIMS 26, Workable 18 |
| Middle description length | 4,775 characters |
| Marked no sponsorship / U.S. citizens only | 58 / 31 |
| Time to fetch, first run | about 25 roles a minute at one request a second per site, so about an hour. Later runs only fetch new roles |
| Loading the 1,410 jobs, T4 | 120 s: 11.7 jobs a second, 29,582 lines through the model |
| Loading them, 2-core CPU | about 0.7 jobs a second (977 jobs after 1,424 s), so over half an hour the first time |
| Loading them, MacBook Pro (Apple silicon, CPU build) | 146 s the first time for 1,401 jobs, about 9.6 jobs a second, with `./engine --serve --live` and no `embed_cache.bin` (measured later the same day) |
| Loading them again, same Mac | 16 s into an empty job file: every line's embedding came from `embed_cache.bin`, so nothing went through the model |
| One match against the list, T4 | about 180 ms, with or without filters, 50 jobs returned |
| CPU build against GPU build | 600 job scores compared, largest difference 0.0001 |

Two things that run changed. The script crashed after about 600 roles when one site cut an answer off half way; that is now a retry, and one bad site can no longer end a run. And the loader gave up on the 2-core CPU after its 30-minute wait; it now waits as long as a first load needs and says how far it is. Both have tests.

Seven of the 1,410 jobs were refused by the engine on that run: their descriptions held nothing it would score (only lines it takes for boilerplate). The loader now sends such a job once more with its title as the text, so it is still listed, marked title-only. The CPU and GPU builds also returned the same jobs in the same top-10 order for all 12 resumes compared.

---

## Public Mode

`./engine --serve --public --live` is how the online copy runs. Without `--public` the server trusts everyone who can reach it, which is right on a laptop and wrong on the internet: any visitor could delete the job list, and a bulk upload of resumes stays on the server where the next visitor could read it.

- **What still works for everyone.** The page, a match, reading a resume into fields, the job list, and the counters.
- **What is refused (403).** Adding or removing a job, every bulk upload with its results and retries, and GPT-2. So one visitor cannot change what the next one sees.
- **Resumes are not kept.** A match reads the resume, answers, and forgets it. The server prints one line per match with counts and timings, never the text. PDFs are read in the browser and only their text is sent.
- **The list still loads.** `--live` starts the fetcher next to the server, and the fetcher has to add jobs. The server makes up a secret at start (32 random hex digits from `/dev/urandom`, or `RME_ADMIN_TOKEN` if it is set), passes it to the fetcher through the environment, and accepts writes that carry it in an `X-Admin-Token` header. The comparison looks at every byte, so the time it takes says nothing about how much of a guess was right.
- **The page follows.** `/stats` says `"public": true`, and the page hides the job box and the bulk buttons, which would only answer "turned off".

**How many people use it.** `/stats` has a `usage` block: every match the server answered, and from how many browsers. The page makes a random id once and keeps it in the browser (localStorage), and sends it with a match. The id says nothing about the person; no address and nothing of the resume is counted or kept. With `--state` the numbers are in `usage.json` there, so they survive a restart. `tests/test_usage.py` checks it (8 checks).

`tests/test_public_server.py` runs 38 checks on a real server: every refused route with no token, a wrong one and an empty one, that the job list is unchanged afterwards, that the right token still writes, and `--public --live` from start to a match.

**Hosting it.** `deploy/huggingface/Dockerfile` builds an image any Docker host can run (the online copy is on Render's free plan; the folder is named after Hugging Face Spaces, where it also works). It clones this repo, compiles the engine, exports MiniLM once (PyTorch is in the build stage only, not in the image that runs), and embeds the internship list into `embed_cache.bin` during the build. With that cache a restart has 1,352 jobs loaded in 18 seconds; without it the same load took about 15 minutes (both measured in a cloud container, CPU only). The server listens on `PORT` when the host sets it.

## A Second Opinion from a Language Model

Off by default. With `--llm`, the best three jobs of each match are also read by a language model running locally in [Ollama](https://ollama.com). It reads the whole resume against the job's requirements and gives a score and one sentence.

```bash
ollama pull qwen2.5:7b
./engine --serve --llm http://127.0.0.1:11434
# also: --llm-model, --llm-top N, --llm-timeout S, --llm-rag (below)
```

```text
Esri       fit 52%   second opinion 75
           JavaScript and TypeScript match, but lacks GIS and DevOps experience.
Hospital   fit  1%   second opinion  0
           No nursing or clinical experience; skills are tech-related.
```

The model never changes the matcher's score or the order of the jobs. If it is down, slow, or does not answer in the asked-for format, the match comes back without its opinion. An answer is remembered, so the same resume against the same job is asked once.

**Is the language model a better judge? Measured, and no.**

The same 237 labelled lines, on a Tesla T4. Each model was shown the whole resume and one requirement, and asked how sure it was that the requirement is met (`bench/eval_llm.py`).

| Judge | AUC | Lines on the right side of the bar | Time per line |
| :--- | :--- | :--- | :--- |
| The matcher (trained scorer) | 0.991 | 95.8% | under 1 ms |
| llama3.2:3b | 0.928 | 88.2% | 444 ms |
| qwen2.5:7b | 0.935 | 95.8% | 1,056 ms |
| The matcher and qwen2.5:7b, averaged | 1.000 | 95.4% | 1,056 ms |

The matcher's numbers here are on lines it was trained on, so the comparison flatters it a little. Even so, neither model ranks the lines better, and both are several hundred times slower. Averaging the matcher with the larger model did rank the lines better than either alone, which suggests the two make different mistakes. But that 1.000 is not a held-out number: it was measured on the same labelled lines the comparison was made on, lines the matcher was also trained on. It is a small set and a lead, not a result, and at a second per line it is too slow to use on every line.

Scoring whole jobs, the larger model picked the same best job as the matcher for all four test resumes. The smaller one disagreed once, and gave a marketing post 70 out of 100 for a systems-programming resume the matcher scored 6%. That is why the default is `qwen2.5:7b`, and why the model's number is shown next to the matcher's and never replaces it.

What it costs, on the T4: about 0.9 s for one job and 2.7 s for the top three. The rest of the match takes milliseconds.

**Retrieval-augmented: the model reads only what the matcher found (`--llm-rag`)**

By default the model is handed the whole resume. With `--llm-rag` it is handed the matcher's own retrieval instead: each requirement of the job, and under it the resume line the matcher took as the answer to that requirement. A requirement the matcher did not count as met says "nothing found". This is retrieval-augmented generation (RAG): a search step picks the evidence, and the language model writes its answer from that evidence only.

```bash
./engine --serve --llm http://127.0.0.1:11434 --llm-rag
```

The model then also has to say which lines its answer rests on, and which requirements nothing covers:

```json
"llm": {
  "score": 70,
  "reason": "Python and SQL pipeline work matches; no React experience shown.",
  "cites": [{"line": 2, "text": "Built a data pipeline in Python and SQL."}],
  "gaps": ["Experience with React on project 2"]
}
```

The engine checks those against what it sent. A line number the model was not shown is dropped, so it cannot cite something it did not read, and a requirement number that does not exist is dropped too. The page shows the cited lines under the model's sentence.

**Measured with real models** (`bench/bench_rag.py`, Tesla T4, Ollama). 16 made-up resumes from `bench/`, half of them "hard" (the same fit in other words). Each is judged against six jobs: two of its own track and four from two other software fields. The AUC is the chance that the model scores a job of the right track above a job of the wrong field. The matcher's own fit on the same pairs is 0.993.

| Model | The model reads | AUC | Plain resumes | Hard resumes | Seconds per job | Failed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5:7b | whole resume | 0.994 | 1.000 | 0.979 | 1.51 | 0 of 96 |
| qwen2.5:7b | retrieved lines (`--llm-rag`) | 0.977 | 0.999 | 0.958 | 2.81 | 0 of 96 |
| llama3.2:3b | whole resume | 0.940 | 1.000 | 0.812 | 1.10 | 0 of 96 |
| llama3.2:3b | retrieved lines (`--llm-rag`) | 0.878 | 0.941 | 0.814 | 1.41 | 0 of 96 |

What that says, plainly:

- **Retrieved lines did not beat the whole resume.** A little worse with the larger model, clearly worse with the small one. The whole resume stays the default.
- **It was not faster either.** The prompt is shorter, but the answer is longer (the cited lines and the list of gaps), and writing the answer is what takes the time.
- **What it buys is an answer that can be checked.** Every `--llm-rag` answer names the lines it rests on, and each of those is a line the matcher counted as an answer. The larger model cited about one line per job.
- **The first version was much worse, and measuring is what found it.** It showed the model the closest resume line for every requirement, met or not. The closest line to an unmet requirement is still some line, and it made wrong jobs look half right: the larger model gave wrong-field jobs 30 out of 100 on average and its AUC was 0.859 (0.755 on hard resumes); the small model's was 0.733. Showing a line only where the matcher counted the requirement as met brought the wrong-field average down to 5 and the AUC up to 0.977.

Read these carefully. 16 resumes and 96 pairs per row is small, the labels come from the bench's families and not from a person, and "wrong field" jobs are an easy negative. Seconds per job moved between runs on the same machine (the first run of a model includes loading it), so treat that column as rough. One known limit of the mode stays: the model sees one line per requirement, so a requirement met only by two lines together can look unmet.

---

## Text Generation (GPT-2)

The engine's first model. It has its own tab on the page.

```bash
python scripts/export.py            # downloads GPT-2 once (500 MB)
./engine "The meaning of life is" -n 60 --temp 0.8 --topk 40
./engine --bench            # tokens/sec, with and without the KV cache
python scripts/verify.py            # compares against PyTorch
```

---

## API

```bash
curl http://127.0.0.1:8080/v1/match \
  -H "Content-Type: application/json" \
  -d '{"resume": "Languages: Python, SQL. Built a REST API.", "top_k": 5}'
```

| Route | What it does |
| :--- | :--- |
| `POST /v1/match` | `resume`, `top_k`, `threshold`. Jobs ranked by fit, with every requirement scored. With `--llm`, the top jobs also carry `llm: {score, reason}` (with `--llm-rag` also `cites` and `gaps`); `"llm": false` skips it. Retrieval fields are listed below |
| `GET /v1/jobs`, `POST /v1/jobs` | List the saved jobs, or add one: `title`, `company`, `url`, `text`. A job list may add `location`, `source`, `category`, `posted` and `fetched` (unix seconds), `no_sponsorship`, `citizen_only`, `title_only` |
| `DELETE /v1/jobs/{id}` | Remove a job |
| `POST /v1/parse` | `resume`. Returns it as fields: name, education, skills, projects, jobs |
| `POST /v1/bulk/jobs` | `jobs`: a list of job posts. Adds them in the background, returns an id |
| `POST /v1/bulk/match` | `resumes`: a list of texts or `{name, resume}`, plus `top_k`, `threshold`. Matches each in the background |
| `GET /v1/bulk/{id}` | Progress: done, failed, retrying, and the failed list with reasons. Add `/items` for every result |
| `POST /v1/bulk/{id}/retry` | Send the failed items round again |
| `POST /v1/embeddings` | `input`: a string or a list. Same format as OpenAI's embeddings API |
| `POST /v1/completions` | `prompt`, `max_tokens`, `temperature`, `top_k`, `stream`. Same format as OpenAI's completions API |
| `GET /stats`, `GET /health`, `GET /v1/models` | Counters (with `job_list`: how many listed jobs, per list, and when it was last read), a liveness check, the loaded models |

Extra fields for `POST /v1/match`:

| Field | What it does |
| :--- | :--- |
| `"retrieve"` | `"hybrid"`, `"dense"` or `"keyword"`: how the candidate jobs are picked |
| `"candidates"` | 1 to 3000: how many jobs go on to scoring |
| `"posted_within_hours"`, `"category"`, `"hide_no_sponsorship"`, `"hide_citizen_only"`, `"hide_title_only"`, `"exclude"`, `"min_fit"` | The job-list filters, see [Live Internship List](#live-internship-list) |
| `"rules": false` | The line-by-line score alone, without the must-have and years checks |
| `"today": 202612` | The month that "present" means in the resume's dates, as YYYYMM. Default: now. For results that can be repeated |
| `"debug": true` | Adds `candidate_ids` to the answer: the job ids in retrieval order |
| `"dense_weight"`, `"keyword_weight"` | The merge weights for this request. Only read with `"debug": true` |

The answer always has `retrieve` (the mode that was used) and `store_calls` (searches sent to the vector store). `timing_ms` has a `keyword` entry next to the others.

What the two checks did is in the answer too. Every job has `fit_lines` (the line-by-line score, before the checks), `must_have_missing` (the required must-haves the resume does not show), `years_asked`, `years_shown` and `skills_listed_only` (skills the resume has only in its skills list). `fit` is `fit_lines` times the two factors. Every requirement has `must_have` (what the line insists on, or an empty string), `must_have_shown` and `skills_listed_only`. The answer as a whole has `rules`, `resume_years` and `resume_degree` (0 none, 1 associate, 2 bachelor, 3 master, 4 doctorate). All earlier fields are unchanged.

Flags for the same thing when starting the engine:

| Flag | What it does |
| :--- | :--- |
| `--retrieve hybrid\|dense\|keyword` | How candidates are picked. Default `hybrid` |
| `--dense-weight F` | How much the meaning ranking counts in the merge. Default 1 |
| `--keyword-weight F` | How much the keyword ranking counts in the merge. Default 1 |
| `--no-rules` | Score line by line only, without the must-have and years checks |

The server is written on raw POSIX sockets: one thread per connection, size limits and timeouts on everything a client controls, and streaming over server-sent events. It listens on 127.0.0.1 only; `--host 0.0.0.0` opens it up.

---

## Train the Scorer

```bash
./engine --train-scorer data/scorer_train.tsv     # writes scorer.txt
```

It prints the loss as it falls and the comparison table above. Logistic regression by batch gradient descent with a small L2 penalty, written out in `scorer.cpp`. `data/scorer_train.tsv` holds the 237 labelled lines as numbers only: no resume or job text. Delete `scorer.txt` and the hand-tuned formula is used instead.

---

## Project Structure

```text
src/
├── main.cpp               # Command line and benchmarks
├── engine/                # The inference engine, written from scratch
│   ├── model.*            # GPT-2 weight loader and CPU engine
│   ├── tokenizer.*        # GPT-2's tokenizer (byte-pair encoding)
│   ├── encoder.*          # MiniLM and the reranker on the CPU
│   ├── wordpiece.*        # MiniLM's tokenizer (matches Hugging Face)
│   ├── unicode_tables.h   # Tables the tokenizer needs (generated)
│   ├── ops.h              # Shared math: matmul, layernorm, GELU
│   └── generate.h         # Text generation loop
├── gpu/                   # The CUDA kernels
│   ├── gpu.cu             # GPT-2's kernels and KV cache
│   ├── gpu_encoder.cu     # MiniLM's kernels: many texts in one batch
│   ├── gpu_common.h       # Kernel launch macro and error checks
│   └── cuda_shim.h        # Fake CUDA, for machines with no GPU
├── matching/              # Finding and scoring the jobs that fit
│   ├── matcher.*          # Splits resumes and job posts, runs the whole match
│   ├── bm25.*             # Keyword search (BM25 index) and the rank merge (RRF)
│   ├── vector_store.*     # Built-in search and the Qdrant client
│   ├── scorer.*           # Logistic regression: predict, and train
│   ├── fit_rules.*        # Must-haves (licence, certification, degree), years, listed or used
│   ├── resume.*           # Resume text to fields
│   └── embed_cache.h      # LRU cache of embeddings, saved to disk
└── server/                # The HTTP side
    ├── server.*           # HTTP server on raw sockets
    ├── bulk.*             # Bulk uploads: journal, retries, failed list
    ├── work_queue.h       # The waiting line the bulk workers take work from
    ├── llm.*              # The optional language-model step (talks to Ollama)
    ├── http_client.*      # One HTTP request over a raw socket (Qdrant, Ollama)
    └── json.*             # Small JSON reader and writer

tools/                     # fetch_jobs.py: reads the internship lists and loads the engine; job_facts.py: what a post says about place, class year, graduation, company size
scripts/                   # export*.py: weights into flat binary files
                           # verify*.py: check every model against PyTorch
                           # gen_unicode_tables.py: writes the tokenizer's tables
tests/                     # test_*.cpp: C++ tests with no model (bulk, retrieval, scoring rules)
                           # test_*.py: against a running server, and the job fetcher
                           # check_*_page.py: the page, driven in a real browser
                           # fake_ollama.py: a stand-in language-model server
                           # fixtures/: the lists' real layout, made-up companies
bench/                     # bench_*.py: speed, recall and RAG measurements
                           # eval_llm.py: the language model against labelled lines
                           # jobs.json, resumes.json: 120 made-up posts, 48 resumes
eval/                      # The engine's scores against an independent judge (Claude):
                           # the test pairs, run_engine.py, judge.py, metrics.py, and the results;
                           # split.py, halves.py and IMPROVEMENT_PROTOCOL.md: the tuning and held-out halves
data/                      # The labelled lines the scorer was trained on
docs/                      # Badge images for this page
.github/workflows/         # tests.yml: the build and the tests on every push
                           # fetch-jobs.yml: re-reads the internship lists every 6 hours
Makefile                   # make engine, engine_cuda, engine_emu, the C++ tests, and make eval
demo.html                  # The page (the engine serves this file). Built from web/, do not edit by hand
web/                       # The page's source
├── page.html              # markup and styles
├── src/*.ts               # the script, in TypeScript (strict)
└── build.mjs              # type-checks, compiles and writes demo.html
deploy/huggingface/        # Dockerfile and card for the online copy
scorer.txt                 # The trained weights (the engine loads this file)
```

**Where to start reading.** A match runs top to bottom through `src/matching/matcher.cpp`, in `Matcher::match`. The meaning side: `src/engine/encoder.cpp` turns each line into a MiniLM embedding (`src/gpu/gpu_encoder.cu` on a GPU), and `src/matching/vector_store.cpp` searches them in one batched request. The keyword side is `src/matching/bm25.cpp`, which also merges the two rankings (`rrf_fuse`). Then `src/matching/scorer.cpp` scores the shortlist.

---

## Testing

```bash
python scripts/verify_minilm.py     # tokenizer and embeddings against PyTorch
python scripts/verify.py            # GPT-2 against PyTorch
python scripts/verify_reranker.py   # reranker (after: python scripts/export_reranker.py)
./engine --serve &
python tests/test_server.py       # every route, good input and bad
make test_bulk              # bulk logic: retries, failed list, restart
make test_retrieval         # keyword search and the rank merge (no model)
make test_rules             # must-haves, years, listed or used (no model)
python eval/test_eval.py    # the evaluation scripts: statistics, the split, the comparison of two engines
python tests/test_bulk_server.py  # bulk on a real server: refused writes, kill -9
python tests/test_llm_server.py   # language-model step: model down, slow, or nonsense
python tests/test_fetch_jobs.py   # the job fetcher, with no network and no engine
python tests/test_live_server.py  # job-list fields and every filter on a real server
python tests/test_fetch_push.py   # the fetcher loading a real server, and removing old roles
python tests/test_public_server.py   # --public: matching works, every write is refused
cd web && npm ci && npm run check   # the page: strict TypeScript, and demo.html matches its sources
```

```text
ALL PASSED
```

`make test_retrieval` runs 49 checks with no model: the word splitting (c++, c#, .net, node.js, ci/cd), BM25 ranking and length normalisation, add / replace / remove, the name removal, the merge on a hand-worked example, and that a batch search gives the same hits as a loop. `make test_bulk` runs 31. `make test_rules` runs 119, with texts written for the test: the years a line asks for and the ones it does not ("21 years old", "in the last three years"), licences, certifications, degrees and initials, the lines that are wishes and not demands, initials found as written or spelled out, and what is read from a resume. `test_server.py` runs 39, ten of them on the must-have and years checks through the API, `test_bulk_server.py` 23 and `test_llm_server.py` 34. `eval/test_eval.py` runs 31. All pass.

The live list has three more. `test_fetch_jobs.py` runs 163 checks with no network: both list formats (the JSON file and the README tables, HTML rows and markdown rows), closed and malformed entries, the merge, every hiring system's link and answer, redirects, the cache, and what happens when a site is down, slow or answers rubbish. Its files in `tests/fixtures/` use the lists' real layout with made-up companies. `test_live_server.py` runs 74 on a real server: the fields are stored, survive a restart, wrong types are refused, and each filter alone and together, including that a hidden job never becomes a candidate. `test_fetch_push.py` runs 27 with the fetcher and the server together, including `--live` from start to stop: the list arrives with nobody running a command, a newer list is picked up at the next round, and the helper is gone when the server stops.

The bulk actions on the page have their own check, `tests/check_bulk_page.py`. It needs Python Playwright and a server you start first; the two commands are at the top of the file. `tests/check_live_page.py` does the same for the live list: the filters, the tags on a card, Apply, and the applied marks (36 checks, including a second visitor and a phone-sized window).

Every push to GitHub runs these by itself (GitHub Actions, `.github/workflows/tests.yml`): the build with warnings treated as errors, the three `make` tests, the job fetcher's test, the evaluation scripts' test, then with the real MiniLM weights the PyTorch check, the five server tests and the recall bench.

The server tests also pass under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer with eight clients adding jobs and matching at the same time. So do both bulk tests and the language-model test.

---

## Current Scope & Limitations

- **The score is a guide, not a verdict.** The scorer was trained on 237 lines from four resumes and six posts, labelled by one person, and many of the "not met" lines are easy ones. Nothing has been checked against real hiring outcomes.
- **Job posts need headings.** Sorting lines into required and preferred relies on headings like "Requirements". Posts without them are scored on every line.
- **Fixed skills list.** About 220 names. A tool that is not on it is only compared by meaning.
- **The must-have and years checks are plain text rules.** They find a licence, certification or degree by the words around it and by initials, so one written in a way they do not expect is missed, and a list that happens to hold initials can be read as a demand. Years are years of any work, not of the kind the post asks for. A held-out test showed a modest gain in agreement with a judge, on made-up texts ([How Accurate Is It?](#how-accurate-is-it)).
- **The resume reader is rules, not a model.** It handles the usual layout and puts what it cannot place under "other". Text copied out of a two-column PDF in the wrong order will confuse it.
- **Files are read in the browser.** PDFs and images use PDF.js and Tesseract.js from a CDN, and only the text goes to the server. Reading text out of an image can misread letters.
- **Simple GPU kernels.** One thread per output. Correct and batched, but not tuned.
- **One user.** There is one saved job list and no login. GPT-2 requests run one at a time.
- **The live list depends on other people's lists and sites.** If a list changes its file format, the README table is the fallback; if both change, the run stops and leaves the engine as it was. A description can only be fetched where a public feed or `JobPosting` data exists, so some roles are scored on the title alone and say so. The sponsorship and citizenship flags are the lists' own, not checked against the posting. The kind of role is the list's category where it gives one and a keyword guess from the title otherwise.
- **A title-only score is weak.** It compares the resume with one line. Treat it as "this role exists", open the post, and read it.
- **`--live` needs Python 3 on the machine** and the engine started from the repo folder, because the helper is a Python script. Without either, the server says so and runs as before. The first load on a laptop CPU takes minutes, since every line of every post goes through the model once; after that the embeddings are cached.
- **The engine holds 3,000 jobs** in memory, and a match returns at most 50. The fetcher keeps roles posted in the last 30 days by default, which was about half of that when this was written.
- **Applied marks are per browser.** Clearing site data removes them, and they are not shared between devices.
- **Bulk has limits.** A batch holds up to 500 items and 8 MB, a running batch cannot be cancelled, and the model work still runs one item at a time. On the page, PDF files in bulk, the "server unreachable" message and the 8 MB message were not verified.
- **The keyword index is in memory.** It lives inside the engine, and Qdrant's sparse vectors are not used. So the keyword side does not scale past one machine. That is fine at this size, since the engine holds every job in memory anyway.
- **The recall bench is small and made up.** 48 resumes and 120 posts written for the test, labelled by family and not by real hiring. One or two points is noise, and nothing was tuned on it.
- **Scoring is what limits the top 10 now.** On the bench the final top 10 is the same for every retrieval method, even with no cut at all. With only 120 jobs the cut loses little, so the scoring stage is the limit, not retrieval.
- **The reranker is optional and off by default.** It did not improve accuracy and is very slow on a CPU.
- **The old-Qdrant fallback is untested.** Only Qdrant 1.20.2 was available.
- **The language model is a second opinion, not a judge.** It was less accurate than the matcher line by line, a small model can be confidently wrong, and it adds seconds. With `--llm`, resume and job text is sent to the Ollama server you point it at, so keep that on your own machine. A resume could also contain text written to steer the model. The text is fenced off and the reply is forced into a score and a sentence, but the score can still be nudged, which is one more reason it never replaces the matcher's.
- **Bulk batches are kept on disk.** Resumes sent to `/v1/bulk/match` sit in the `bulk/` folder on the server until the batch is dropped (the 20 newest batches are kept).
- **Tokenizer edge cases.** MiniLM's tokenizer matches Hugging Face on normal text; about 0.4% of random Unicode strings differ, all on rare characters. GPT-2's may split emoji differently.
- **Qdrant over plain HTTP** with no API key, so it is for a local Qdrant.

---

## Tech Stack

- **Languages:** C++17, CUDA. Python for exporting weights and for tests
- **Models:** all-MiniLM-L6-v2, GPT-2 (124M), cross-encoder/ms-marco-MiniLM-L-6-v2, logistic regression trained in-repo, and optionally any Ollama model (tested: qwen2.5:7b, llama3.2:3b)
- **Systems:** POSIX sockets and threads, server-sent events, LRU cache, hand-written JSON and tokenizers, a work queue with retries and an append-only journal
- **Search:** BM25 keyword index and Reciprocal Rank Fusion written here, built-in exact vector search, Qdrant over REST
- **Verification:** PyTorch and Hugging Face as the reference, ASan, UBSan, TSan
