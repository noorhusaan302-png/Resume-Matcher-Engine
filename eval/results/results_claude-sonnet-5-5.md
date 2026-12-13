Engine against judge `claude-sonnet-5-5`: 96 pairs (12 resumes, 16 jobs).

| Measure | Value | 95% interval |
| :--- | ---: | :--- |
| Spearman rank correlation | 0.839 | 0.746 to 0.903 |
| Kendall tau-b | 0.685 | 0.599 to 0.754 |
| Spearman inside one resume's jobs, mean | 0.718 | |
| Same word next to the score (weak / partial / fair / strong) | 84% | |
| Same word or the one next to it | 95% | |
| Engine's best job is the judge's best | 83% | of 12 resumes |
| Engine's best job is in the judge's top three | 100% | |
| Missing keywords the judge also lists (precision) | 44% | 955 engine keywords |
| Judge's missing requirements the engine lists (recall) | 70% | 443 judge items |
| Mean difference between the two scores, in points | 8.2 | engine mean 25.2, judge mean 22.6 |

Where the words differ (rows: judge, columns: engine):

| judge \ engine | weak | partial | fair | strong |
| :--- | ---: | ---: | ---: | ---: |
| weak | 67 | 4 | 1 | 0 |
| partial | 3 | 3 | 1 | 2 |
| fair | 1 | 2 | 3 | 0 |
| strong | 0 | 1 | 0 | 8 |

| Bar | Engine says so | Judge says so | Both | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fair match or better (50+) | 15 | 15 | 11 | 73% | 73% |
| Strong match (70+) | 10 | 9 | 8 | 80% | 89% |

| Written to be | Pairs | Engine, mean score | Judge, mean score |
| :--- | ---: | ---: | ---: |
| strong | 11 | 74.7 | 85.0 |
| fair | 20 | 41.4 | 35.0 |
| poor | 65 | 11.9 | 8.2 |

| Engine against the judge, on | Pairs | Spearman (95% interval) | Kendall | Same word | Same or next | Mean difference |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| All pairs | 96 | 0.839 (0.746 to 0.903) | 0.685 | 84% | 95% | 8.2 |
| Either side gives 35 or more | 29 | 0.661 (0.450 to 0.831) | 0.474 | 48% | 83% | 13.5 |

Judge cost: $0.501 for 111 answers in 112 requests (184995 input and 13096 output tokens, at $2.00 and $10.00 per million; prices from https://platform.claude.com/docs/en/about-claude/pricing).

The judge against itself, 15 pairs read twice: mean difference 0.8 points, largest 5, same score 73%, same word 93%.
