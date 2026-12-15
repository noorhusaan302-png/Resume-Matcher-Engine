# Protocol for changing the scoring

Written on 13 December 2026, before any scoring code was changed. Sections 1 to 6 were frozen then.
Section 7 is the log, filled in as the work went on.

The aim: make the engine's fit score agree better with the judge on the pairs that are not obvious, and
show it on resumes that were never used to choose a rule or a number.

## 1. The split

`python eval/split.py` writes `eval/data/split_large.json`, the same file every time (seed 20261213).

- **Resumes.** The 66 resumes of the large set are put in strata: software or not, and plain, hard, or
  written for the evaluation. Each stratum is cut in two at random. 34 resumes are the tuning half, 32 the
  held-out half, 752 pairs each. A resume is on one side only.
- **Job posts.** Every resume is paired with posts from all over the set, so the posts cannot be kept away
  from the held-out resumes. They are cut in two as well (by family, 68 and 66), for a stricter check:
  held-out resumes against held-out posts (379 pairs) are pairs where neither text was read or tuned on.
  Only posts of the tuning half are read when a rule is designed.
- **Read before the split.** Six resumes and five posts had been printed while the code was being read.
  They are pinned to the tuning side (`PINNED` in `split.py`), and the rest of each stratum is drawn around them.
- The cut reads ids, families and kinds. No engine score and no judge score.

## 2. What may be used for what

- **Tuning half** (tuning resumes; for reading texts, tuning posts only): every design decision, every
  constant, every "does this rule help". As often as needed.
- **Held-out half**: scored at the end, to report. At most three candidate engines are ever scored on it.
  `eval/halves.py` writes every run on held-out resumes to `eval/results/heldout_looks.jsonl`, so the count
  cannot be forgotten. A look needs a `--note` saying why.
- The engine is frozen before the first look. If that look shows a rule doing harm, the rule may be taken
  out (a second look confirms the engine that is kept). No constant is changed because of a held-out number.

## 3. Measures

All against `claude-sonnet-5-5`'s cached answers (`eval/results/judge_claude-sonnet-5-5_large.jsonl`).
Nothing is asked of the API again.

- **Primary:** Spearman on the non-trivial pairs of the held-out half. Non-trivial is fixed now, so that
  before and after are measured on the same pairs: the judge gives 35 or more, or the engine *as it is
  today* gives 35 or more. (The published "either side gives 35 or more" is this set for today's engine:
  515 pairs, Spearman 0.40.) The published definition, with each engine's own scores, is reported next to it.
- **Secondary:** Spearman on all pairs; the word next to the score (same band); precision and recall of
  "strong" (70+); Spearman inside one resume's jobs; nDCG@10; the engine's best job is the judge's best, or
  in its top three; mean absolute difference in points.
- **Intervals:** bootstrap, 2,000 rounds, whole resumes drawn again (seed 1). The difference after - before
  comes from the same draws (paired), with its own 95% interval and the share of draws in which the new
  engine is not better.
- **Other judges:** the same comparison against `claude-opus-5-5` and `claude-haiku-5-5` on the pairs they
  read, to see that a gain is not one judge's taste.

## 4. Baseline, the engine as published

Scores reproduced first: `python eval/run_engine.py large` with the unchanged engine gave all 1,504 rows
identical to the published `engine_scores_large.jsonl`.

| Measure | All 66 resumes, 1,504 pairs | Tuning, 752 pairs | Held out, 752 pairs | Held-out resumes x held-out posts, 379 pairs |
| :--- | :--- | :--- | :--- | :--- |
| Non-trivial pairs | 515 | 248 | 267 | 141 |
| Spearman, non-trivial (primary) | 0.396 (0.308 to 0.479) | 0.415 (0.278 to 0.536) | 0.378 (0.257 to 0.491) | 0.268 (0.077 to 0.448) |
| Spearman, all pairs | 0.801 (0.777 to 0.823) | 0.806 (0.769 to 0.839) | 0.793 (0.762 to 0.821) | 0.779 (0.722 to 0.826) |
| Spearman inside a resume's jobs | 0.781 | 0.783 | 0.778 | 0.748 |
| Same word | 74.5% | 76.3% | 72.7% | 69.9% |
| Strong: precision | 64.0% | 62.0% | 66.7% | 66.7% |
| Strong: recall | 47.0% | 59.6% | 36.9% | 34.5% |
| nDCG@10 | 0.913 | 0.923 | 0.903 | 0.915 |
| Best job is the judge's best | 59.1% | 61.8% | 56.2% | 46.9% |
| Best job in the judge's top three | 87.9% | 88.2% | 87.5% | 81.2% |
| Mean absolute difference, points | 10.8 | 10.5 | 11.2 | 11.6 |

The first column is the published result (0.80, 0.78, 75%, 64%, 47%, 0.91, 59%, 88%, 0.40 on 515 pairs).
These baseline runs are the first three lines of `heldout_looks.jsonl`. They show the old engine only.

## 5. What will be tried

Three rules, from the error analysis in `results/disagreements_claude-sonnet-5-5_large.md`, kept only if the
tuning half says they help:

1. **Must-haves.** A required line that names a licence, certification, degree, clearance or a number of
   years has to be shown by the resume itself. Close wording does not count. A missing one cuts the fit.
2. **Years and level.** Years asked for by the post against years the resume shows (dates, titles), and the
   level in the title (intern, junior, senior, staff). A clear gap costs. Being over-qualified costs little.
3. **Listed or used.** A skill that is only in a skills list counts for less than one in a line of work.

Each rule is one sentence and one or two named constants in the code. A rule that does not help on the
tuning half is dropped and listed in the log.

## 6. Keeping the test set out of the rules

- No word is added to the skills lexicon, and no list of credential names is written. A credential is
  recognised by the words around it that any post uses ("licence", "certified", "degree", "clearance",
  "years of"), and what is then looked for in the resume is taken from the post's own line.
- The lists that are written are general English, not this set's vocabulary: degree levels (associate,
  bachelor, master, doctorate), level words (intern, junior, senior, staff, principal, lead), number words.
- No pair, resume, post or family is named in the code. No rule is tied to a family.
- What was already known before the split and cannot be un-known: the README's summary of the 30 largest
  disagreements (one line each, both halves) and the six resumes and five posts pinned above. The three
  rules come from that summary. Their constants do not: those are set on the tuning half.
- Unit tests use texts written for the tests, not the evaluation's.

## 7. Log

### 7.1 What was built, on the tuning half only

All in `src/matching/fit_rules.h` and `.cpp`, with the constants at the top of the header.

| Rule | In one sentence | Constant |
| :--- | :--- | :--- |
| Must-have, said with a word | A required line that says licence, certification, clearance or a degree level is met only if the resume has its initials (as written, or spelled out), the word it is about, or the degree; each one missing multiplies the fit | `MUST_MISSING_FACTOR` 0.65 |
| Must-have, initials only | The same for a required line that names something by initials and has no lexicon skill ("Two years of ICU experience"), with a smaller cut | `INITIALS_MISSING_FACTOR` 0.80 |
| How many count | No more than two missing must-haves are counted | `MUST_MISSING_MAX` 2 |
| The line itself | A qualification line whose must-have is not shown scores at most this, required or nice-to-have | `UNMET_LINE_SCORE` 0.20 |
| Years | The most years a required line asks for against the years the resume shows; with a share g missing the fit is multiplied by 1 - 0.40 x sqrt(g); more years than asked changes nothing | `YEARS_GAP_PENALTY` 0.40 |
| Which years | What the resume says about itself, unless its dates cover more than twice as much; then, and with no statement, its dates of work | `SAID_YEARS_TRUST` 2 |
| Listed or used | A skill only in the skills list is reported (`skills_listed_only`) but counts in full | `LISTED_SKILL_CREDIT` 1.0 |

How the constants were set. Each was tried over a range on the tuning half; the primary measure was flat across
the range (0.56 to 0.59 for every value of the must-have factor from 0.4 to 0.8, of the line cap from 0.05 to 0.5,
of the count from 1 to 3; rising slowly with the years penalty from 0.2 to 0.6). So round values from the
cautious end of each range were taken, not the best one.

Decisions the tuning half made:

- **Listed or used: not scored.** Counting a listed-only skill as 0.9, 0.8, 0.6, 0.4 or 0 of a used one made
  the primary measure worse each time (0.415 to 0.409, 0.402, 0.387, 0.371, 0.343 with nothing else changed).
  The engine now tells the two apart and reports it; the score does not use it.
- **Initials without the word "license".** Kept, with a smaller cut than a worded credential: lines such as
  "CDL-A and one year of ..." carry the must-have with no such word. Without them the primary measure was
  0.53, with them 0.57 to 0.59.
- **"X or Y".** A line is a demand only if every side of the "or" names initials or a credential. "High school
  diploma or GED" had been read as "GED is a must" and cut good fits.
- **One of a line's initials is enough.** A resume that shows ACLS rarely writes BLS as well. Asking for every
  one: 0.566. Asking for one: 0.555. The lenient form was kept, since a wrong cut does more harm than a missed one.
- **Over-qualified: no rule.** Experienced resumes against intern and junior posts: the judge's mean is
  above the engine's on the tuning half (53 against 49), so nothing is cut.
- **Level words in titles: no rule.** Every post titled senior, staff or lead in the set also states its years,
  so a title rule changed no score and could not be tested. Not added.
- **Word coverage for lines without a lexicon skill: dropped.** Scaling such a line by the share of its rarer
  words found in the resume raised the primary measure (0.415 to about 0.47) but halved the recall of "strong"
  and lowered top-1, because it marks down every fit told in other words.
- **Years "of what": dropped.** Treating the years as missing when the resume lacks the subject's word
  ("five years of forklift operation") added 0.01 to 0.02 and would cut reworded resumes.
- **Short lines.** "RN license" or "BLS and ACLS" used to be dropped as too short to compare by meaning. They
  are now kept when they are a qualification that names a must-have, for the rules only (not searched, and
  not scored with `--no-rules`). No change on the tuning half (0.555 before and after).
- Two bugs in reading years, found by listing the tuning resumes: "130 students a year" read as one year of
  experience, and "12-year battery life" as twelve. Fixed. The primary measure went from 0.555 to 0.544: one
  of the bugs had been cutting a career changer whom the judge also scored low.

One slip, written down: while tuning, a table of must-have labels was printed that included labels from posts
of the held-out half (their initials, such as the name of a certification; not the lines). From then on those
were hidden. It touches only the stricter check (held-out posts), not the held-out resumes.

Tuning half, engine frozen (752 pairs, 34 resumes; `python eval/halves.py --half tuning --after eval/results/engine_scores_large_v2.jsonl`):

| Measure | Before | After | After - before (95% interval) |
| :--- | :--- | :--- | :--- |
| Spearman, non-trivial (primary) | 0.415 (0.278 to 0.536) | 0.544 (0.429 to 0.642) | +0.129 (0.051 to 0.221) |
| Spearman, all pairs | 0.806 | 0.843 | +0.037 (0.024 to 0.050) |
| Spearman inside a resume's jobs | 0.783 | 0.817 | +0.033 (0.021 to 0.046) |
| Same word | 76.3% | 80.1% | +3.7 points (1.2 to 6.6) |
| Strong: precision | 62.0% | 67.4% | +5.4 points (-0.4 to 12.7) |
| Strong: recall | 59.6% | 55.8% | -3.8 points (-9.8 to 0.0) |
| nDCG@10 | 0.923 | 0.931 | +0.009 (0.001 to 0.017) |
| Best job is the judge's best | 61.8% | 67.6% | +5.9 points (-5.9 to 17.6) |
| Best job in the judge's top three | 88.2% | 91.2% | +2.9 points (0.0 to 8.8) |
| Mean absolute difference, points | 10.5 | 8.9 | -1.5 (-2.2 to -0.9) |

These numbers are optimistic: the rules and constants were chosen on these resumes.

With `--no-rules` the new engine gives the published scores again: all 1,504 rows identical in every field.

### 7.2 The engine is frozen here

Before the first look at the held-out half. First 16 characters of each file's SHA-256:

```
2f2f34ac1cc7534e  src/matching/fit_rules.cpp
5b77dcd47c5b091a  src/matching/fit_rules.h
b35788b6a91605ef  src/matching/matcher.cpp
adaccc16d3ab9de1  src/matching/matcher.h
```

`eval/results/engine_scores_large_v2.jsonl` holds this engine's scores for all 1,504 pairs.

### 7.3 The held-out half

One changed engine was scored on the held-out half, once: the frozen one above. Nothing was changed afterwards.

`eval/results/heldout_looks.jsonl` has nine lines. Lines 1 to 3 are the baseline of section 4 (the old engine
against itself). Lines 4 to 9 are all the same frozen engine: line 4 is the look that counts (held-out resumes,
judge `claude-sonnet-5-5`); line 5 the stricter check on held-out posts; lines 6 and 7 the two other judges on
the pairs they read; line 8 repeats line 4 (a loop over the three judges ran it again); line 9 is all 66 resumes
together, for the README's full-set row.

Held-out resumes, 752 pairs of 32 resumes, 267 of them non-trivial
(`python eval/halves.py --half heldout --after eval/results/engine_scores_large_v2.jsonl --note ...`):

| Measure | Before (95% interval) | After (95% interval) | After - before (95% interval) | Draws where it is not better |
| :--- | :--- | :--- | :--- | ---: |
| Spearman, non-trivial (primary) | 0.378 (0.257 to 0.491) | 0.497 (0.384 to 0.609) | +0.119 (0.052 to 0.183) | 0.1% |
| Spearman, all pairs | 0.793 (0.762 to 0.821) | 0.830 (0.802 to 0.854) | +0.037 (0.028 to 0.046) | 0.0% |
| Spearman inside a resume's jobs | 0.778 (0.745 to 0.806) | 0.822 (0.798 to 0.845) | +0.045 (0.029 to 0.060) | 0.0% |
| Same word | 72.7% (68.5 to 76.8) | 76.3% (72.6 to 79.8) | +3.6 points (1.4 to 6.2) | 0.0% |
| Strong: precision | 66.7% (52.4 to 81.8) | 78.8% (64.5 to 93.3) | +12.1 points (4.2 to 21.5) | 0.1% |
| Strong: recall | 36.9% (23.3 to 50.9) | 40.0% (25.4 to 54.9) | +3.1 points (0.0 to 8.1) | 13.3% |
| nDCG@10 | 0.903 (0.876 to 0.926) | 0.924 (0.899 to 0.944) | +0.020 (0.010 to 0.032) | 0.0% |
| Best job is the judge's best | 56.2% (40.6 to 75.0) | 53.1% (37.5 to 71.9) | -3.1 points (-9.4 to 0.0) | 100.0% |
| Best job in the judge's top three | 87.5% (75.0 to 96.9) | 87.5% (75.0 to 96.9) | 0.0 points (-9.4 to 9.4) | 64.0% |
| Mean absolute difference, points | 11.2 (10.1 to 12.2) | 9.7 (8.8 to 10.7) | -1.5 (-2.1 to -0.9) | 0.0% |

The stricter check, held-out resumes against held-out posts only (379 pairs, 141 non-trivial): primary 0.268
(0.077 to 0.448) to 0.397 (0.214 to 0.557), difference +0.129 (0.049 to 0.226). Spearman on all pairs 0.779 to
0.816, +0.038 (0.023 to 0.053). Same word 69.9% to 73.1%. Best job the judge's best 46.9% to 56.2%, in its top
three 81.2% to 93.8%. Mean absolute difference 11.6 to 10.2.

The published "either side gives 35 or more", with each engine's own scores, on all 1,504 pairs: 0.396 on 515
pairs before, 0.457 on 461 pairs after. That comparison is not on the same pairs (54 fewer: pairs the new
engine now has under 35, as the judge does), which is why the primary measure fixes the set. On the fixed 515
pairs it is 0.396 to 0.521, +0.125 (0.074 to 0.181).

The other judges, on the pairs they read (about 200 in each half). The non-trivial set is by that judge's score.

| Judge, half | Pairs (non-trivial) | Primary, before | After | After - before (95% interval) | Spearman, all pairs: after - before | Mean absolute difference: after - before |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `claude-opus-5-5`, tuning | 200 (65) | 0.464 | 0.601 | +0.138 (-0.014 to 0.299) | +0.031 (0.015 to 0.049) | -1.8 (-2.8 to -0.8) |
| `claude-opus-5-5`, held out | 200 (66) | 0.428 | 0.490 | +0.062 (-0.095 to 0.233) | +0.041 (0.019 to 0.064) | -1.3 (-2.1 to -0.5) |
| `claude-haiku-5-5`, tuning | 198 (64) | 0.511 | 0.649 | +0.139 (0.004 to 0.274) | +0.018 (0.002 to 0.034) | -2.0 (-2.9 to -1.1) |
| `claude-haiku-5-5`, held out | 197 (61) | 0.410 | 0.482 | +0.072 (-0.100 to 0.236) | +0.033 (0.014 to 0.054) | -1.4 (-2.3 to -0.5) |

### 7.4 What the numbers say, and do not

- The gain on the held-out resumes is about the size of the gain on the tuning resumes (+0.119 against
  +0.129 on the primary measure), and its interval does not reach zero. The rules were not fitted to the
  tuning resumes' own wording.
- It is a modest gain. 0.50 on the non-trivial pairs is still far from two judges against each other (0.96 to
  0.98 on all pairs), and the interval of the held-out value is wide (0.38 to 0.61): 32 resumes.
- "Best job is the judge's best" went down by one resume of 32 on the held-out half (18 to 17) and up by two
  of 34 on the tuning half. Neither is distinguishable from no change.
- The recall of "strong" did not improve (36.9% to 40.0% held out, 59.6% to 55.8% tuning). The rules only take
  points away, so they can make "strong" more often right (precision 66.7% to 78.8% held out) but cannot find
  a strong fit the line-by-line score missed.
- With the two other judges the direction is the same on every measure, but on 61 to 66 non-trivial pairs the
  primary measure's gain is not significant by itself (+0.06 and +0.07 held out, intervals from -0.10 to
  +0.24). Agreement over all pairs and the mean difference improve significantly with all three judges.
- The posts are shared by the two halves. The stricter check on held-out posts shows the same gain
  (+0.129), with the slip of section 7.1 noted against it.
- The recall bench (`bench/bench_recall.py`, labels from job families, 48 resumes): the first cut is unchanged
  (the rules do not touch retrieval). After scoring, hybrid: recall@10 0.698 before and after, nDCG@10 0.843 to
  0.835, reciprocal rank of the first strong fit 0.937 to 0.927. A paired bootstrap over the resumes puts the
  nDCG change at -0.008 (-0.027 to +0.013); it is lower for 29 resumes and higher for 12, so it leans down. The family labels count a senior post as a full fit for a two-year
  resume of the same track, which is what the years rule marks down: of the 29 same-track pairs of tuning
  resumes that the rules moved, 18 moved towards the judge.

### 7.5 Known wrong cuts, left in

Seen in the tables after the look. Not fixed, because fixing them now would be tuning on what the look showed.

- A list that happens to hold initials ("networking: subnets, routing, DNS and load balancers") is read as
  asking for the initials. Cost: the fit times 0.80.
- A line that offers a certification as one of several ways ("from work, a certification, ...") is read as
  asking for the certification's subject word.
- "MBA or CFA": a degree named next to a credential that is not a degree is still read as a required degree.
- Years are years of any work. Five years as a driver count as five years for "five years of forklift
  operation".
- An experienced person against a post for new graduates or students is not marked down.
