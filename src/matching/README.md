# matching

Finding and scoring the jobs that fit a resume.

A match, in order (`matcher.cpp`, `Matcher::match`):

1. Split the resume and each job post into lines (`resume.*`, `matcher.*`).
2. First cut, two ways at once:
   - meaning: each resume line becomes a MiniLM embedding (`src/engine/encoder.cpp`), and `vector_store.*` searches them all in one batched request (built-in store or Qdrant);
   - keywords: `bm25.*` ranks the jobs by the resume's words.
3. Merge the two rankings with reciprocal rank fusion (`rrf_fuse` in `bm25.cpp`) and keep the top 30.
4. Score each requirement of those 30 jobs with the trained logistic regression (`scorer.*`, weights in `scorer.txt` at the top of the repo).
5. Two checks on the whole job (`fit_rules.*`, plain text rules with their constants at the top of the header): a required licence, certification or degree that the resume does not show, and fewer years than the post asks for, each cut the fit. `--no-rules` leaves them out.

`embed_cache.h` keeps embeddings already computed, so the same line is never embedded twice.
