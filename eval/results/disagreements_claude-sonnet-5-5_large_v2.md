# The 30 largest disagreements of the published engine, after the must-have and years rules

The same 30 pairs as in `disagreements_claude-sonnet-5-5_large.md`, with the groups they were put in then, next to the score of the engine with the rules of `src/matching/fit_rules.h` (`engine_scores_large_v2.jsonl`). Nothing here was read again by hand: the groups are the old ones, the numbers are the new ones. 14 of the 30 are pairs of tuning resumes, which the rules were set on, and 16 of held-out resumes. The column says which.

| Group | Pairs | Mean gap before, points | Mean gap after | Closer to the judge | Further | Unchanged |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Must-have missing, nearby wording scored as met | 10 | 45.0 | 21.5 | 10 | 0 | 0 |
| Reworded or transferable fit missed | 9 | 48.2 | 49.4 | 1 | 2 | 6 |
| Seniority, years or level ignored | 6 | 45.8 | 34.0 | 3 | 0 | 3 |
| Judge too generous | 3 | 43.3 | 43.3 | 0 | 0 | 3 |
| Other | 1 | 43.0 | 43.0 | 0 | 0 | 1 |
| Listed skill counted as experience | 1 | 39.0 | 39.0 | 0 | 0 | 1 |
| All 30 | 30 | 45.7 | 35.9 | 14 | 2 | 14 |

What the table says:

- **Must-haves:** all ten are closer and the gap is halved. It is not closed: one missing licence multiplies the fit by 0.65 or 0.80, and the judge gives such a pair about 10.
- **Years:** three of six are closer, two of them because a degree or licence was missing and not because of the years. The years rule itself caught none of the six. In two the person is experienced and the post is for new graduates or students, which no rule covers. In the others the resume has the years in total (five, seven) but not in the kind of work the post asks for (two years of audit, three in accounts payable): the rule counts years of any work.
- **A fit told in other words** is still missed. Two of the nine got worse, both by a cut that looks wrong: a list of networking topics that names DNS (pair 7), and a line that offers a certification as one of several ways to have met it (pair 10).
- The rest did not move.

| # | Pair | Half | Judge | Engine before | Engine after | Group | What the rules found |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| 1 | `frontend-vue-r2 x frontend-vue-3` | held out | 90 | 31 | 31 | Reworded or transferable fit missed | nothing |
| 2 | `accounting-ap-r1 x accounting-audit-4` | held out | 12 | 68 | 39 | Seniority, years or level ignored | missing: bachelor's degree |
| 3 | `warehouse-forklift-r2 x driver-cdl-5` | held out | 12 | 68 | 47 | Must-have missing, nearby wording scored as met | missing: CDL |
| 4 | `driver-delivery-r1 x warehouse-picker-4` | tuning | 78 | 27 | 27 | Reworded or transferable fit missed | nothing |
| 5 | `driver-delivery-r1 x warehouse-forklift-4` | tuning | 8 | 59 | 38 | Must-have missing, nearby wording scored as met | missing: OSHA |
| 6 | `warehouse-forklift-r2 x driver-cdl-3` | held out | 8 | 58 | 36 | Must-have missing, nearby wording scored as met | missing: CDL |
| 7 | `devops-cloud-r2 x devops-cloud-1` | tuning | 68 | 19 | 15 | Reworded or transferable fit missed | missing: DNS |
| 8 | `security-soc-r2 x eval-j-sec-intern` | tuning | 78 | 30 | 34 | Reworded or transferable fit missed | nothing |
| 9 | `driver-cdl-r1 x warehouse-forklift-4` | tuning | 12 | 60 | 42 | Must-have missing, nearby wording scored as met | missing: OSHA |
| 10 | `devops-cloud-r2 x eval-j-devops-newgrad` | tuning | 80 | 32 | 21 | Reworded or transferable fit missed | missing: Some hands-on experience with AWS, from work, a certifica... |
| 11 | `accounting-audit-r1 x accounting-audit-4` | tuning | 50 | 97 | 97 | Seniority, years or level ignored | nothing |
| 12 | `warehouse-picker-r2 x warehouse-picker-4` | held out | 88 | 41 | 41 | Reworded or transferable fit missed | nothing |
| 13 | `nursing-hospital-r2 x nursing-hospital-5` | tuning | 22 | 69 | 32 | Seniority, years or level ignored | missing: RN, bachelor's degree |
| 14 | `warehouse-forklift-r2 x warehouse-picker-4` | held out | 72 | 26 | 26 | Reworded or transferable fit missed | nothing |
| 15 | `nursing-hospital-r1 x nursing-hospital-4` | tuning | 35 | 81 | 81 | Seniority, years or level ignored | nothing |
| 16 | `driver-cdl-r2 x warehouse-picker-4` | held out | 55 | 11 | 11 | Judge too generous | nothing |
| 17 | `driver-cdl-r2 x driver-delivery-3` | held out | 55 | 12 | 12 | Reworded or transferable fit missed | nothing |
| 18 | `data-streaming-r1 x backend-pygo-3` | held out | 50 | 7 | 7 | Judge too generous | nothing |
| 19 | `warehouse-picker-r2 x warehouse-forklift-5` | held out | 68 | 25 | 25 | Reworded or transferable fit missed | nothing |
| 20 | `warehouse-picker-r1 x warehouse-picker-4` | held out | 95 | 52 | 52 | Other | nothing |
| 21 | `driver-delivery-r2 x warehouse-picker-4` | held out | 66 | 23 | 23 | Judge too generous | nothing |
| 22 | `nursing-homecare-r2 x nursing-hospital-5` | tuning | 8 | 50 | 17 | Must-have missing, nearby wording scored as met | missing: RN, bachelor's degree, BLS, ACLS |
| 23 | `nursing-homecare-r2 x nursing-homecare-5` | tuning | 15 | 56 | 29 | Must-have missing, nearby wording scored as met | missing: RN |
| 24 | `warehouse-forklift-r1 x driver-cdl-4` | held out | 12 | 53 | 29 | Must-have missing, nearby wording scored as met | missing: CDL, DOT |
| 25 | `warehouse-forklift-r1 x driver-cdl-5` | held out | 12 | 53 | 37 | Must-have missing, nearby wording scored as met | missing: CDL |
| 26 | `nursing-homecare-r2 x nursing-hospital-1` | tuning | 8 | 48 | 14 | Must-have missing, nearby wording scored as met | missing: RN, ICU, BLS, ACLS |
| 27 | `warehouse-forklift-r1 x driver-cdl-3` | held out | 10 | 50 | 31 | Must-have missing, nearby wording scored as met | missing: CDL |
| 28 | `accounting-audit-r1 x accounting-audit-5` | tuning | 40 | 80 | 80 | Seniority, years or level ignored | nothing |
| 29 | `backend-java-r1 x devops-cloud-2` | tuning | 15 | 54 | 54 | Listed skill counted as experience | nothing |
| 30 | `accounting-ap-r1 x accounting-ap-5` | held out | 42 | 81 | 76 | Seniority, years or level ignored | nothing |

## The new engine's own 30 largest

They are in `results_claude-sonnet-5-5_large_v2.json` under `largest_disagreements`. They were not read and grouped by hand, so that the held-out resumes stay unread. By the numbers: the largest gap is 60 points (59 before) and the 30th is 38 (39 before). In 6 of the 30 the engine is the higher of the two (17 before), in 24 the lower: what is left is mostly fits the engine misses, not fits it invents. 17 are resumes of the four non-software families (24 before). 17 of the pairs were already among the old 30. In 8 a rule cut the score.
