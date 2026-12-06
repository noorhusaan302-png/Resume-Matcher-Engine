# The recall bench data

Two files, used by `bench/bench_recall.py` to check whether the first cut of a
match finds the right jobs: `jobs.json` (120 made-up job posts) and
`resumes.json` (48 made-up resumes).

Everything here was written for this test. No real people or companies.

## Families and tracks

12 families, 2 tracks each, 5 posts per track.

| Family | Tracks | | Family | Tracks |
| :--- | :--- | :--- | :--- | :--- |
| backend | java, pygo | | security | appsec, soc |
| frontend | react, vue | | embedded | firmware, drivers |
| mobile | ios, android | | warehouse | forklift, picker |
| devops | cloud, sre | | driver | cdl, delivery |
| data | batch, streaming | | nursing | hospital, homecare |
| ml | nlp, vision | | accounting | ap, audit |

Warehouse, driver, nursing and accounting are not software jobs (the kind of
roles a staffing agency fills).

## Plain and hard resumes

Each track has 2 resumes, so 24 plain and 24 hard. A **plain** resume uses the
field's usual vocabulary. A **hard** one is the same real fit described in other
words: outcomes instead of buzzwords, or a career changer.

## Traps, on purpose

- "driver" is a truck driver in one family, a Linux device driver in another.
- Java against JavaScript.
- Data pipelines against CI/CD pipelines.
- Five resumes are by people whose surname is a job word (Driver, Cook, Packer).

## Labels

From the families, not from a person reading results and not from real hiring.
For a resume: the 5 posts of its own track are a strong fit, the 5 posts of the
other track in its family are a partial fit, the other 110 are no fit.

## Run it

```bash
python bench/bench_recall.py --weights "3:1,1:3" --score-all
```

Needs `minilm.bin`; starts its own engine; standard library only. `--qdrant URL`
keeps the vectors in Qdrant, `--out file.json` writes every number. The results
are in the main README.

## Limits

48 resumes is small, so one or two points is noise. The texts are made up. The
labels are by family, not by who was hired. Nothing was tuned on this set, and
tuning on it would only fit this set.
