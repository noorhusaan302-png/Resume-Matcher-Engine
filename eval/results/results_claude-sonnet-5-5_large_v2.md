Engine against judge `claude-sonnet-5-5`: 1504 pairs (66 resumes, 134 jobs).

| Measure | Value | 95% interval |
| :--- | ---: | :--- |
| Spearman rank correlation | 0.838 | 0.819 to 0.856 |
| Kendall tau-b | 0.654 | 0.634 to 0.674 |
| Spearman inside one resume's jobs, mean | 0.819 | |
| Same word next to the score (weak / partial / fair / strong) | 78% | |
| Same word or the one next to it | 94% | |
| Engine's best job is the judge's best | 61% | of 66 resumes |
| Engine's best job is in the judge's top three | 89% | |
| Missing keywords the judge also lists (precision) | 52% | 7631 engine keywords |
| Judge's missing requirements the engine lists (recall) | 47% | 7178 judge items |
| Mean difference between the two scores, in points | 9.3 | engine mean 22.3, judge mean 23.6 |

Where the words differ (rows: judge, columns: engine):

| judge \ engine | weak | partial | fair | strong |
| :--- | ---: | ---: | ---: | ---: |
| weak | 1041 | 59 | 17 | 0 |
| partial | 58 | 38 | 15 | 9 |
| fair | 50 | 46 | 42 | 12 |
| strong | 7 | 12 | 43 | 55 |

| Bar | Engine says so | Judge says so | Both | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fair match or better (50+) | 193 | 267 | 152 | 79% | 57% |
| Strong match (70+) | 76 | 117 | 55 | 72% | 47% |

| Engine against the judge, on | Pairs | Spearman (95% interval) | Kendall | Same word | Same or next | Mean difference |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| All pairs | 1504 | 0.838 (0.819 to 0.856) | 0.654 | 78% | 94% | 9.3 |
| Either side gives 35 or more | 461 | 0.457 (0.370 to 0.541) | 0.312 | 29% | 79% | 17.9 |
| Drawn from: adjacent family | 456 | 0.619 (0.553 to 0.678) | 0.444 | 82% | 95% | 9.2 |
| Drawn from: far family | 528 | 0.577 (0.490 to 0.650) | 0.431 | 98% | 99% | 4.7 |
| Drawn from: same family | 520 | 0.741 (0.679 to 0.794) | 0.554 | 55% | 87% | 14.1 |
| Job level: intern | 192 | 0.892 | 0.725 | 70% | 95% | 10.0 |
| Job level: junior | 182 | 0.795 | 0.609 | 52% | 77% | 18.1 |
| Job level: mid | 787 | 0.858 | 0.681 | 83% | 95% | 7.8 |
| Job level: senior | 343 | 0.816 | 0.638 | 87% | 98% | 7.7 |
| Resume: hard | 544 | 0.817 | 0.627 | 77% | 91% | 9.8 |
| Resume: intern | 144 | 0.818 | 0.650 | 88% | 96% | 8.0 |
| Resume: junior | 96 | 0.810 | 0.630 | 81% | 95% | 8.8 |
| Resume: mid | 104 | 0.836 | 0.651 | 77% | 96% | 8.9 |
| Resume: plain | 544 | 0.869 | 0.692 | 77% | 95% | 9.3 |
| Resume: senior | 72 | 0.889 | 0.723 | 72% | 93% | 9.5 |

| Engine score, tenth | Pairs | Engine, mean | Judge, mean | Judge says fair or better |
| :--- | ---: | ---: | ---: | ---: |
| 0 to 3 | 150 | 1.6 | 3.7 | 0% |
| 3 to 5 | 150 | 3.6 | 4.6 | 0% |
| 5 to 7 | 151 | 5.8 | 7.0 | 1% |
| 7 to 11 | 150 | 8.7 | 9.3 | 0% |
| 11 to 15 | 151 | 13.0 | 11.5 | 1% |
| 15 to 20 | 150 | 17.8 | 18.9 | 4% |
| 20 to 28 | 150 | 23.9 | 28.5 | 17% |
| 28 to 38 | 151 | 32.7 | 34.9 | 24% |
| 38 to 56 | 150 | 45.8 | 46.1 | 44% |
| 56 to 98 | 151 | 70.5 | 71.5 | 86% |

Ranking each resume's jobs, the judge's scores as the truth (65 resumes, 23 jobs each):

| Measure | Engine | 95% interval | A random order |
| :--- | ---: | :--- | ---: |
| nDCG@10 | 0.929 | 0.915 to 0.942 | 0.444 |
| Judge's five best jobs found in the engine's first ten | 94% | 91% to 96% | 44% |

Two judges against each other, and the engine against each, on the 395 pairs every judge read:

|  | Pairs | Spearman (95% interval) | Kendall | Same word | Same or next | Mean difference |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| claude-sonnet-5-5 vs claude-haiku-5-5 | 395 | 0.959 (0.946 to 0.969) | 0.865 | 89% | 100% | 4.2 |
| claude-sonnet-5-5 vs claude-opus-5-5 | 395 | 0.983 (0.977 to 0.987) | 0.923 | 90% | 100% | 2.6 |
| claude-haiku-5-5 vs claude-opus-5-5 | 395 | 0.964 (0.952 to 0.973) | 0.878 | 88% | 100% | 3.9 |
| engine vs claude-sonnet-5-5 | 395 | 0.846 (0.810 to 0.872) | 0.660 | 81% | 94% | 9.0 |
| engine vs claude-haiku-5-5 | 395 | 0.865 (0.834 to 0.889) | 0.691 | 80% | 95% | 8.2 |
| engine vs claude-opus-5-5 | 395 | 0.867 (0.836 to 0.891) | 0.688 | 80% | 94% | 8.4 |
| engine vs mean of the judges | 395 | 0.867 (0.837 to 0.891) | 0.677 | 81% | 95% | 8.2 |

Judge cost: $7.287 for 1654 answers in 1656 requests (2656621 input and 197406 output tokens, at $2.00 and $10.00 per million; prices from https://platform.claude.com/docs/en/about-claude/pricing).

The judge against itself, 150 pairs read twice: mean difference 1.1 points, largest 8, same score 61%, same word 96%.
