Engine against judge `claude-sonnet-5-5`: 1504 pairs (66 resumes, 134 jobs).

| Measure | Value | 95% interval |
| :--- | ---: | :--- |
| Spearman rank correlation | 0.801 | 0.777 to 0.823 |
| Kendall tau-b | 0.612 | 0.589 to 0.634 |
| Spearman inside one resume's jobs, mean | 0.781 | |
| Same word next to the score (weak / partial / fair / strong) | 75% | |
| Same word or the one next to it | 92% | |
| Engine's best job is the judge's best | 59% | of 66 resumes |
| Engine's best job is in the judge's top three | 88% | |
| Missing keywords the judge also lists (precision) | 52% | 7594 engine keywords |
| Judge's missing requirements the engine lists (recall) | 46% | 7178 judge items |
| Mean difference between the two scores, in points | 10.8 | engine mean 25.3, judge mean 23.6 |

Where the words differ (rows: judge, columns: engine):

| judge \ engine | weak | partial | fair | strong |
| :--- | ---: | ---: | ---: | ---: |
| weak | 983 | 86 | 48 | 0 |
| partial | 52 | 33 | 22 | 13 |
| fair | 42 | 40 | 50 | 18 |
| strong | 5 | 9 | 48 | 55 |

| Bar | Engine says so | Judge says so | Both | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fair match or better (50+) | 254 | 267 | 171 | 67% | 64% |
| Strong match (70+) | 86 | 117 | 55 | 64% | 47% |

| Engine against the judge, on | Pairs | Spearman (95% interval) | Kendall | Same word | Same or next | Mean difference |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| All pairs | 1504 | 0.801 (0.777 to 0.823) | 0.612 | 75% | 92% | 10.8 |
| Either side gives 35 or more | 515 | 0.396 (0.308 to 0.479) | 0.263 | 27% | 77% | 18.9 |
| Drawn from: adjacent family | 456 | 0.541 (0.468 to 0.608) | 0.380 | 80% | 93% | 10.6 |
| Drawn from: far family | 528 | 0.508 (0.423 to 0.585) | 0.374 | 97% | 99% | 5.9 |
| Drawn from: same family | 520 | 0.655 (0.589 to 0.716) | 0.473 | 47% | 84% | 16.0 |
| Job level: intern | 192 | 0.853 | 0.686 | 69% | 93% | 10.8 |
| Job level: junior | 182 | 0.745 | 0.560 | 51% | 79% | 18.1 |
| Job level: mid | 787 | 0.833 | 0.651 | 79% | 94% | 9.0 |
| Job level: senior | 343 | 0.815 | 0.638 | 81% | 95% | 11.0 |
| Resume: hard | 544 | 0.779 | 0.587 | 74% | 91% | 10.7 |
| Resume: intern | 144 | 0.769 | 0.593 | 77% | 94% | 10.4 |
| Resume: junior | 96 | 0.728 | 0.545 | 77% | 93% | 11.6 |
| Resume: mid | 104 | 0.757 | 0.565 | 71% | 95% | 10.6 |
| Resume: plain | 544 | 0.839 | 0.653 | 74% | 93% | 11.0 |
| Resume: senior | 72 | 0.874 | 0.704 | 74% | 92% | 10.2 |

| Engine score, tenth | Pairs | Engine, mean | Judge, mean | Judge says fair or better |
| :--- | ---: | ---: | ---: | ---: |
| 0 to 3 | 150 | 2.1 | 4.1 | 0% |
| 3 to 6 | 150 | 4.6 | 5.2 | 0% |
| 6 to 8 | 151 | 7.1 | 7.2 | 1% |
| 8 to 13 | 150 | 10.7 | 9.9 | 1% |
| 13 to 18 | 151 | 15.5 | 12.5 | 2% |
| 19 to 24 | 150 | 21.0 | 19.5 | 5% |
| 24 to 32 | 150 | 28.0 | 27.8 | 17% |
| 32 to 45 | 151 | 38.3 | 36.1 | 27% |
| 45 to 60 | 150 | 52.4 | 45.2 | 43% |
| 60 to 98 | 151 | 73.0 | 68.8 | 81% |

Ranking each resume's jobs, the judge's scores as the truth (65 resumes, 23 jobs each):

| Measure | Engine | 95% interval | A random order |
| :--- | ---: | :--- | ---: |
| nDCG@10 | 0.914 | 0.899 to 0.928 | 0.444 |
| Judge's five best jobs found in the engine's first ten | 92% | 89% to 94% | 44% |

Two judges against each other, and the engine against each, on the 395 pairs every judge read:

|  | Pairs | Spearman (95% interval) | Kendall | Same word | Same or next | Mean difference |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| claude-sonnet-5-5 vs claude-haiku-5-5 | 395 | 0.959 (0.946 to 0.969) | 0.865 | 89% | 100% | 4.2 |
| claude-sonnet-5-5 vs claude-opus-5-5 | 395 | 0.983 (0.977 to 0.987) | 0.923 | 90% | 100% | 2.6 |
| claude-haiku-5-5 vs claude-opus-5-5 | 395 | 0.964 (0.952 to 0.973) | 0.878 | 88% | 100% | 3.9 |
| engine vs claude-sonnet-5-5 | 395 | 0.804 (0.765 to 0.837) | 0.613 | 76% | 92% | 10.7 |
| engine vs claude-haiku-5-5 | 395 | 0.841 (0.805 to 0.869) | 0.660 | 77% | 93% | 9.9 |
| engine vs claude-opus-5-5 | 395 | 0.831 (0.796 to 0.860) | 0.644 | 76% | 93% | 9.9 |
| engine vs mean of the judges | 395 | 0.833 (0.798 to 0.861) | 0.635 | 76% | 94% | 9.9 |

Judge cost: $7.287 for 1654 answers in 1656 requests (2656621 input and 197406 output tokens, at $2.00 and $10.00 per million; prices from https://platform.claude.com/docs/en/about-claude/pricing).

The judge against itself, 150 pairs read twice: mean difference 1.1 points, largest 8, same score 61%, same word 96%.
