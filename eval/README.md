# Engine against an independent judge

Does the engine's fit score agree with what a careful reader would say? Here a language model, Claude,
reads each resume next to each job post and gives its own score. The engine's scores are then compared
with the judge's. The engine never sees the judge's answers and nothing here changes how it scores.

The judge is a model, not a hiring manager. Agreement with it is a second opinion at scale, not ground
truth.

## The set

96 pairs: 12 resumes, each against 8 job posts. All made up. No real people or companies.

| Block | Resumes | Job posts | Pairs |
| :--- | :--- | :--- | ---: |
| new, in `data/` | 8: backend, ML, frontend, data, embedded, restaurant manager, CS student, QA analyst changing career | 8: backend, ML, frontend, data, embedded firmware, intern, full-stack, platform | 64 |
| from the recall bench, `bench/` | 4: backend-java (hard), ml-vision, security-soc (hard), accounting-audit | 8: two backend, two ML, two security, SRE, accounting | 32 |

`data/pairs.jsonl` lists the pairs. Each has a `design` field: how the pair was meant to come out when it
was written (11 strong, 20 fair, 65 poor). That is not used as a label; it only shows the set was built to
hold all three.

## The large set

1,504 pairs, in `data/pairs_large.jsonl`, drawn by `make_pairs.py` with a fixed seed.

- **Resumes, 66.** The 48 of the recall bench (24 plain, 24 "hard": the same fit in other words) and the 18 in
  `data/resumes.jsonl`: the 8 above and 10 more (students in backend, ML, mobile, security and embedded, juniors in
  frontend, data and cloud, a staff backend engineer, and an ML engineer who never uses the field's words).
- **Job posts, 134.** The 120 of the bench and the 14 in `data/jobs.jsonl`: the 8 above and 6 more (ML intern,
  security intern, embedded co-op, associate cloud engineer, staff payments engineer, junior analytics engineer).
  By title: 192 pairs are against intern posts, 182 junior, 787 mid, 343 senior.
- **The draw.** For each resume, 8 jobs of its own family, 8 of a neighbouring family, 8 of any other: 520, 456
  and 528 pairs. Nursing, accounting and the restaurant manager have no neighbouring family, so they get fewer
  pairs. Which families are neighbours is written in `make_pairs.py` (`NEAR`). The draw reads families only: no
  engine score and no judge score, so the set is not shaped by what it measures.

```bash
python eval/make_pairs.py              # writes data/pairs_large.jsonl again, the same file
python eval/run_engine.py large        # the engine's scores: results/engine_scores_large.jsonl
make eval_large                        # the judge on all 1,504 pairs and 150 a second time, then the comparison
# two more judges on the same 400 pairs, picked with a fixed seed, to see how far judges agree with each other:
python eval/judge.py --set large --model claude-opus-5-5 --subset 400 --recheck-n 0 --workers 8 --max-usd 12 --max-requests 600
python eval/judge.py --set large --model claude-haiku-5-5 --subset 400 --recheck-n 0 --workers 8 --max-usd 1 --max-requests 600
python eval/metrics.py --set large     # picks up every judge file that is there
```

On this set `metrics.py` also reports: the same measures for own-family, neighbouring and far pairs, for the
pairs where either side gives 35 or more, by the job's level and the kind of resume; the engine's score in ten
equal groups against the judge's mean (calibration); nDCG@10 and how many of the judge's five best jobs are in
the engine's first ten, per resume, next to what a random order would get; judge against judge on the pairs all
of them read; and the 30 largest disagreements, which were then read and grouped by hand in
`results/disagreements_claude-sonnet-5-5_large.md`.

What it cost on 12 December 2026: $7.18 for `claude-sonnet-5-5` (1,654 answers), $3.87 for `claude-opus-5-5` (400)
and $0.12 for `claude-haiku-5-5` (395 of 400: five answers listed more than five missing items three times running
and were left out, the rubric was not changed for it).

## Changing the scoring: a tuning half and a held-out half

The large set is also what a change to the scoring is tested on. So that a gain is not just a fit to these
66 resumes, they are cut in two before anything is changed: rules and constants are chosen on one half, and
the other is scored once at the end. `IMPROVEMENT_PROTOCOL.md` is the record of the one time this was done
(the must-have and years rules of `src/matching/fit_rules.h`): the rules of the test as written beforehand,
the baseline, what was tried, and every look at the held-out half.

```bash
python eval/split.py                 # the cut: data/split_large.json, the same file every time (fixed seed)
python eval/run_engine.py large v2   # an engine's scores under a name: results/engine_scores_large_v2.jsonl
python eval/halves.py --half tuning --after eval/results/engine_scores_large_v2.jsonl
python eval/halves.py --half heldout --after eval/results/engine_scores_large_v2.jsonl --note "why this look"
python eval/metrics.py --set large --run v2     # the full tables for that run: results/results_<judge>_large_v2.md
```

- **The cut.** 34 resumes for tuning, 32 held out, 752 pairs each, by strata (software or not; plain, hard, or
  written for the evaluation). The job posts are cut in two as well, for a stricter check
  (`--posts heldout`), because every resume meets posts from the whole set.
- **`halves.py`** measures two engines on the same half against the same judge answers, with a bootstrap over
  whole resumes for each number and, from the same draws, for the difference (a paired bootstrap). Its primary
  measure is Spearman on the non-trivial pairs, where the set is fixed by the judge and the *first* engine, so
  both are measured on the same pairs. `--judge` picks another judge, on the pairs it read.
- **Every run on held-out resumes is logged** in `results/heldout_looks.jsonl`, and needs a `--note`. The file
  is the count of how often that half was looked at. Anyone who tunes on this set again should know that the
  held-out half has now been looked at once.
- **The files of the two engines.** `engine_scores_large.jsonl` and `results_*_large.*` are the engine before
  the rules (`ENGINE_FLAGS=--no-rules` gives its scores again, all 1,504 rows identical).
  `engine_scores_large_v2.jsonl` and `results_*_large_v2.*` are the engine with them.
  `disagreements_*_large_v2.md` puts the old 30 largest gaps next to the new scores.
- **`"today"`.** `run_engine.py` tells the engine that "present" in a resume's dates means December 2026, the
  month the set was written and judged, so the years rule gives the same scores in any later month.

## Run it

```bash
make eval_engine                 # the engine's score for every pair (needs minilm.bin). Already done: results/engine_scores.jsonl
export ANTHROPIC_API_KEY=...     # read from the environment only
python eval/judge.py --dry-run   # what the run may cost, before spending anything
make eval                        # the judge reads every pair, then the comparison is printed
```

`make eval_mock` runs the same steps with a stand-in judge, no key and no network. It is for testing the
scripts. Its files have `mock` in their names, every table it prints says so, and `metrics.py` refuses a
file that mixes the two.

| File | What it does |
| :--- | :--- |
| `run_engine.py` | Starts an engine, adds the jobs, matches each resume against all of them. Writes `results/engine_scores.jsonl` and, for this machine, `results/engine_run.json` |
| `judge.py` | Asks the judge about each pair and keeps every answer in `cache/` |
| `metrics.py` | Compares the two. Writes `results/results_<judge>.json` and `.md` |
| `test_eval.py` | Checks these scripts: the statistics by hand-worked values, the answer check, the request against a stand-in server, the cut and the two-engine comparison |
| `split.py`, `halves.py` | The tuning and held-out halves, and one engine against another on one of them (above) |

## The judge

- **Model.** `claude-sonnet-5-5` by default (`--model` changes it). Model names and prices were read on
  12 December 2026 from <https://platform.claude.com/docs/en/models/overview> and
  <https://platform.claude.com/docs/en/about-claude/pricing>: $2 per million input tokens, $10 per million
  output tokens.
- **Rubric.** One fixed prompt, in `judge.py` (`RUBRIC`). It asks for the share of the post's requirements
  the resume shows, required lines counting most, and ties the numbers to the page's own words: strong
  from 70, fair from 50, partial from 35.
- **Answer.** JSON only: `score` (0 to 100), `missing` (at most five short phrases), `summary` (one
  sentence). The API is asked for that format, the script checks it again, and a wrong answer is asked
  for again, at most three times.
- **No temperature.** The current API version (`2026-10-21`) refuses the `temperature` parameter on every
  model, so the judge cannot be pinned to 0. How steady it is gets measured instead: 15% of the pairs,
  picked at random with a fixed seed, are read twice and the two scores compared.
- **Cache.** `cache/<model>/<hash>.json`, keyed by the model and a hash of the whole request. A second
  run asks nothing again.
- **Spend.** The cost is the API's own token counts times the price above. The run stops before a
  request that could take it over `--max-usd` (default $2.50) or after `--max-requests` (default 150).
  The full run is 111 requests. Thinking tokens are billed as output, so the cost depends on how much
  the model thinks: about $0.75 at 400 output tokens an answer, at most about $2.50.
- **The key** is read from `ANTHROPIC_API_KEY` and goes into one request header. It is never printed or
  written to a file.

## What is measured

- **Rank agreement.** Spearman's rho and Kendall's tau-b over all pairs, with 95% intervals from a
  bootstrap (2,000 rounds) that draws whole resumes again, because the eight pairs of one resume are not
  independent.
- **The word next to the score.** Weak, partial, fair or strong, by the page's bars (35, 50, 70), for
  both scores. Accuracy, and the table of where they differ.
- **Best job for each resume.** Is the engine's first choice the judge's first, or in its top three.
- **Missing keywords.** The engine's row (named skills and phrases) against the judge's `missing` list.
  Two phrases count as the same when one is inside the other as whole words. Precision: the share of the
  engine's keywords the judge also lists. Recall: the share of the judge's items the engine lists.
- **The judge itself.** Cost, and the score difference on the pairs it read twice.

## Limits

- The small set, 96 pairs from 12 resumes, is small: wide intervals, and two thirds are poor fits on purpose. Go by the large set.
- The texts are made up, and most pairs are poor fits on purpose, which is easy to agree on. Look at
  the table of words and the within-resume number, not only the overall correlation.
- The missing-keyword numbers are low by construction: the judge names at most five things, the engine
  lists every named skill, and the comparison is by string, so "Postgres" and "relational database" do
  not count as the same.
- The three judges are all Claude models. They agree with each other closely, and can share blind spots.
- On the small set, with only 16 jobs loaded, the engine's "a second company has to say it" rule for keywords is off (it
  needs 50 jobs). The row on the live list is stricter than the one measured here.
- These fixtures are sent to Anthropic's API when the judge runs. The engine itself still sends nothing
  anywhere.
