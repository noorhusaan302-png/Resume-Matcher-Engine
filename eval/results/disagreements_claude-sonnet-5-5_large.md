# The 30 largest disagreements, large set

Engine against `claude-sonnet-5-5`, the 30 pairs with the largest score difference of 1,504. Each was read and put in one group by hand. The groups are one reader's call; a pair that fits two is counted under the one that explains more of the gap.

| Group | Pairs | Share |
| :--- | ---: | ---: |
| Must-have missing, nearby wording scored as met | 10 | 33% |
| Reworded or transferable fit missed | 9 | 30% |
| Seniority, years or level ignored | 6 | 20% |
| Judge too generous | 3 | 10% |
| Listed skill counted as experience | 1 | 3% |
| Other | 1 | 3% |

24 of the 30 are resumes from the four non-software families (warehouse, driver, nursing, accounting), which are 328 of the 1,504 pairs. In 17 the engine is the higher of the two, in 13 the lower.

| # | Pair | Engine | Judge | Group | What happened |
| ---: | :--- | ---: | ---: | :--- | :--- |
| 1 | `frontend-vue-r2 x frontend-vue-3` | 31 | 90 | Reworded or transferable fit missed | Two years of Vue work told without the post's words; engine meets 2 of 9 lines |
| 2 | `accounting-ap-r1 x accounting-audit-4` | 68 | 12 | Seniority, years or level ignored | AP clerk against a senior internal auditor: accounting words match, five years of audit and CPA do not exist |
| 3 | `warehouse-forklift-r2 x driver-cdl-5` | 68 | 12 | Must-have missing, nearby wording scored as met | No CDL; loading trailers on a farm reads like the driving lines |
| 4 | `driver-delivery-r1 x warehouse-picker-4` | 27 | 78 | Reworded or transferable fit missed | Entry-level seasonal post; a delivery driver's lifting and scanning carry over |
| 5 | `driver-delivery-r1 x warehouse-forklift-4` | 59 | 8 | Must-have missing, nearby wording scored as met | No forklift experience; truck and loading words match the post |
| 6 | `warehouse-forklift-r2 x driver-cdl-3` | 58 | 8 | Must-have missing, nearby wording scored as met | No CDL or endorsements; equipment words match |
| 7 | `devops-cloud-r2 x devops-cloud-1` | 19 | 68 | Reworded or transferable fit missed | Cloud migration and infrastructure as code described without naming AWS or Terraform |
| 8 | `security-soc-r2 x eval-j-sec-intern` | 30 | 78 | Reworded or transferable fit missed | Sysadmin doing alert triage and phishing work, none of it in SOC vocabulary |
| 9 | `driver-cdl-r1 x warehouse-forklift-4` | 60 | 12 | Must-have missing, nearby wording scored as met | Truck driver against a forklift lead: no forklift work |
| 10 | `devops-cloud-r2 x eval-j-devops-newgrad` | 32 | 80 | Reworded or transferable fit missed | Same resume as 7 against a junior cloud post |
| 11 | `accounting-audit-r1 x accounting-audit-4` | 97 | 50 | Seniority, years or level ignored | Two years of audit against a senior role asking five and supervision; engine meets 11 of 11 |
| 12 | `warehouse-picker-r2 x warehouse-picker-4` | 41 | 88 | Reworded or transferable fit missed | Order picking told as outcomes; engine meets 3 of 8 |
| 13 | `nursing-hospital-r2 x nursing-hospital-5` | 69 | 22 | Seniority, years or level ignored | New RN against a role asking BSN, four years and charge experience |
| 14 | `warehouse-forklift-r2 x warehouse-picker-4` | 26 | 72 | Reworded or transferable fit missed | Farm and co-op loading work against an entry-level picker post |
| 15 | `nursing-hospital-r1 x nursing-hospital-4` | 81 | 35 | Seniority, years or level ignored | Six-year RN against a residency open only to new graduates |
| 16 | `driver-cdl-r2 x warehouse-picker-4` | 11 | 55 | Judge too generous | Yard jockey with no picking; the judge gives 55 because the post asks for no experience |
| 17 | `driver-cdl-r2 x driver-delivery-3` | 12 | 55 | Reworded or transferable fit missed | Long-haul driver against a local medical delivery post; licence and record carry over |
| 18 | `data-streaming-r1 x backend-pygo-3` | 7 | 50 | Judge too generous | Streaming engineer against a junior Django post; the judge credits general Python |
| 19 | `warehouse-picker-r2 x warehouse-forklift-5` | 25 | 68 | Reworded or transferable fit missed | Grocery order picker against an entry-level forklift post that trains |
| 20 | `warehouse-picker-r1 x warehouse-picker-4` | 52 | 95 | Other | A plain, strong picker resume; the post's lines on availability and age are never answered by a resume |
| 21 | `driver-delivery-r2 x warehouse-picker-4` | 23 | 66 | Judge too generous | Delivery driver against the no-experience picker post |
| 22 | `nursing-homecare-r2 x nursing-hospital-5` | 50 | 8 | Must-have missing, nearby wording scored as met | LPN against an RN step-down role: no RN licence |
| 23 | `nursing-homecare-r2 x nursing-homecare-5` | 56 | 15 | Must-have missing, nearby wording scored as met | LPN against an RN supervisor role |
| 24 | `warehouse-forklift-r1 x driver-cdl-4` | 53 | 12 | Must-have missing, nearby wording scored as met | Forklift operator against a CDL post: no CDL |
| 25 | `warehouse-forklift-r1 x driver-cdl-5` | 53 | 12 | Must-have missing, nearby wording scored as met | Forklift operator against a flatbed CDL post |
| 26 | `nursing-homecare-r2 x nursing-hospital-1` | 48 | 8 | Must-have missing, nearby wording scored as met | LPN against an ICU RN post |
| 27 | `warehouse-forklift-r1 x driver-cdl-3` | 50 | 10 | Must-have missing, nearby wording scored as met | Forklift operator against a tanker CDL post |
| 28 | `accounting-audit-r1 x accounting-audit-5` | 80 | 40 | Seniority, years or level ignored | CPA with five years against an internship for students |
| 29 | `backend-java-r1 x devops-cloud-2` | 54 | 15 | Listed skill counted as experience | Java engineer who containerized services once, against a senior DevOps post |
| 30 | `accounting-ap-r1 x accounting-ap-5` | 81 | 42 | Seniority, years or level ignored | Three years in AP against a lead role asking six and a team |
