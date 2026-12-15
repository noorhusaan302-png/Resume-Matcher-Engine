# Qwen3 against MiniLM: should the engine switch?

Short answer: not yet. Qwen3-Embedding-0.6B finds the right jobs a little more often in the first cut, but once the
scorer is fitted again for it, the final ranking and the agreement with the judge are the same as MiniLM's. MiniLM has
about 22M parameters and Qwen3 about 600M, so the switch would cost a lot for a gain that does not survive to the end.

All numbers are in [bench/results/embed_compare.md](../bench/results/embed_compare.md), written by
`python bench/embed_compare.py`. The test ran Qwen3 through the `sentence-transformers` library first, as planned, before
writing any C++ or CUDA for it.

## How it was tested

- The same data as the rest of the repo: the recall bench (120 posts, 48 resumes) and the 1,504 judged pairs.
- First, a check that the Python version gives the engine's own numbers. It does: the largest difference in fit is
  0.00005, which is the engine's four printed decimals.
- Qwen3 was tried three ways: no instruction, an instruction on the resume line, and an instruction on the job line. Also
  shorter vectors (the first 384 or 256 of its 1,024 numbers).
- The shipped scorer was fitted to MiniLM's cosines, so it is not fair to Qwen3. The fair comparison fits the scorer
  again for each model, in folds of whole resumes, so no resume is scored by a scorer that saw it.
- Intervals are 95% bootstrap intervals over whole resumes. Nine Qwen3 set-ups are compared on many measures with no
  correction, so a p value just under 0.05 here or there is expected by chance.

## What changed

| Measure | MiniLM | Best Qwen3 | Difference (95% interval) |
| :--- | ---: | ---: | :--- |
| First cut, meaning only: strong job in the top 10 | 0.904 | 0.958 | +0.054 (+0.021 to +0.092) |
| First cut, hybrid (the default): strong job in the top 10 | 0.933 | 0.950 | +0.017 (-0.004 to +0.042) |
| Line stand-in AUC, trained scorer | 0.873 | 0.914 | +0.041 (+0.030 to +0.054) |
| End to end nDCG@10, scorer fitted again | 0.864 | 0.882 | +0.019 (-0.000 to +0.039) |
| Judge Spearman, all 1,504 pairs, scorer fitted again | 0.831 | 0.843 (job-line instruction, 384 numbers) | +0.011 (-0.003 to +0.027) |
| Judge Spearman, the 515 hard pairs | 0.441 | 0.457 | +0.015 (-0.023 to +0.054) |

What this says:

1. **Qwen3 is better at the first cut when it works alone.** With meaning only, it puts a strong job in the top 10 more
   often, and the interval stays above zero. With the engine's default hybrid (keywords plus meaning), most of that gain
   is gone, because the keywords were already catching what MiniLM missed.
2. **Qwen3 tells "right kind of job" lines apart better.** The line stand-in AUC goes up by about 0.04 and the interval
   is clear of zero. But this stand-in is easier than the real question ("is this requirement met"), and the real
   labelled lines are stored as numbers only, so they could not be embedded with Qwen3.
3. **At the end, it is a tie.** After the scorer is fitted again, the final ranking and the agreement with the judge move
   by one or two hundredths, and every interval includes zero. On the hard pairs, where the engine is weakest (about
   0.44), Qwen3 does not help.
4. **The instruction matters.** Plain Qwen3 with the shipped scorer drops a lot against the judge (0.801 to 0.593),
   because its cosines sit in a different range. With an instruction and a refitted scorer, it is back level with
   MiniLM. So any switch has to retrain the scorer.
5. **A side finding.** One Qwen3 embedding of the whole resume against one of the whole post, with no lines and no
   scorer, ranks jobs about as well as the engine's full line-by-line pipeline (nDCG@10 0.881 against 0.843). That is a
   cheap first cut worth trying later, since Qwen3 reads the whole text and MiniLM stops at 256 tokens.

## Decision

Keep MiniLM in the engine for now. The gains are early in the pipeline and disappear by the final score, and Qwen3 is
about 27 times larger, which matters for a from-scratch C++/CUDA engine. Speed was not measured in this test.

Worth trying next:

- Qwen3 (or the whole-text version) only for the first cut, with MiniLM still scoring the lines.
- Labelled requirement lines stored with their text, so the real scorer test can be run on any model.
- The hard pairs, where neither model is good. A better embedding did not fix them, which points at the scoring rules
  instead (the must-have and years checks were a first step there).
