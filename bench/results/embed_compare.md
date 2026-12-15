# MiniLM against Qwen3 embeddings: the numbers

Written by `python bench/embed_compare.py`. The write-up is in [docs/QWEN3_VS_MINILM.md](../../docs/QWEN3_VS_MINILM.md).

- Intervals are 95% bootstrap intervals that draw whole resumes again.
- "vs MiniLM" is the paired difference (the same resumes for both models) with its interval. p is a sign-flip test on the
  per-resume differences (recall bench) or a paired bootstrap (the rest). An interval that holds 0 is not a difference.
- Nine Qwen3 set-ups are each compared with MiniLM on many measures. No p value here is corrected for that, so one or two
  below 0.05 are expected by chance alone.
- qwen3 = no instruction. qwen3-inst-resume = instruction on the resume line. qwen3-inst-req = instruction on the job line.
  @N = the first N numbers of the embedding, scaled back to unit length.

## 0. Does the Python version reproduce the engine? (library MiniLM against the engine's MiniLM)

| Check | Result |
| :--- | :--- |
| Fit worked out in Python from the engine's own features, largest difference from the engine's fit | 0.00012 |
| Best cosine per requirement, library MiniLM against the engine, largest difference (7264 resume/job pairs) | 0.00005 |
| Fit, library MiniLM in Python against the engine run here, largest / mean difference | 0.00005 / 0.000013 |
| Fit against the committed eval/results/engine_scores_large.jsonl, 1504 pairs: largest / mean difference | 0.00005 / 0.000017 |
| Same, pairs differing by more than 0.0005 | 0 |
| Spearman against the judge: Python / committed engine scores | 0.8007 / 0.8007 |
| Recall bench, first 50 candidates in the same order as the engine's: meaning-only / hybrid | 44 / 45 of 48 resumes |
| Recall bench, top 10 after scoring identical to the engine's: keyword / meaning-only / hybrid | 48 / 48 / 48 of 48 |
| Recall bench first-cut means, largest gap to the README's table | 0.0047 |

The engine prints four decimals, which is the 0.00005. Where a candidate list differs from the engine's, two jobs with almost the same
votes swapped places, or jobs with no vote at all came out in another order; the means are the same to four decimals. The gap to the
README's table is the engine itself: built from the current code it gives the numbers in the minilm rows below, a few thousandths
from the README's (keyword any@10 0.644 against 0.642, hybrid strong@10 0.933 against 0.938).

## 1. Recall bench (120 posts, 48 resumes)

**First cut, meaning only**

| Model | any@10 | any@30 | any@50 | strong@10 | strong@30 | any@30 vs MiniLM | strong@10 vs MiniLM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.710 | 0.940 (0.915 to 0.960) | 0.977 | 0.904 (0.846 to 0.954) | 0.996 | - | - |
| qwen3 | 0.777 | 0.956 (0.931 to 0.977) | 0.992 | 0.958 (0.925 to 0.987) | 1.000 | +0.017 (-0.006 to +0.037), p=0.220 | +0.054 (+0.021 to +0.092), p=0.005 |
| qwen3-inst-resume | 0.758 | 0.946 (0.910 to 0.975) | 0.983 | 0.938 (0.892 to 0.975) | 0.992 | +0.006 (-0.021 to +0.031), p=0.768 | +0.033 (-0.008 to +0.079), p=0.215 |
| qwen3-inst-req | 0.754 | 0.935 (0.906 to 0.963) | 0.985 | 0.946 (0.912 to 0.975) | 0.996 | -0.004 (-0.029 to +0.019), p=0.870 | +0.042 (+0.004 to +0.083), p=0.059 |

**First cut, hybrid 1:1 (the engine's default)**

| Model | any@10 | any@30 | any@50 | strong@10 | strong@30 | any@30 vs MiniLM | strong@10 vs MiniLM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.698 | 0.935 (0.906 to 0.963) | 0.979 | 0.933 (0.892 to 0.967) | 0.987 | - | - |
| qwen3 | 0.733 | 0.954 (0.927 to 0.977) | 0.992 | 0.950 (0.917 to 0.979) | 1.000 | +0.019 (-0.002 to +0.042), p=0.167 | +0.017 (-0.004 to +0.042), p=0.309 |
| qwen3-inst-resume | 0.737 | 0.948 (0.921 to 0.973) | 0.981 | 0.946 (0.908 to 0.975) | 1.000 | +0.012 (-0.012 to +0.038), p=0.450 | +0.012 (-0.013 to +0.042), p=0.563 |
| qwen3-inst-req | 0.723 | 0.935 (0.900 to 0.969) | 0.977 | 0.942 (0.904 to 0.975) | 0.987 | -0.000 (-0.021 to +0.021), p=1.000 | +0.008 (-0.017 to +0.033), p=0.769 |

**Plain against hard resumes (24 each), first cut**

| Model | Retrieve | any@30 plain | any@30 hard | hard vs MiniLM | strong@10 plain | strong@10 hard | hard vs MiniLM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | dense | 0.979 | 0.900 (0.862 to 0.933) | - | 0.975 | 0.833 (0.733 to 0.925) | - |
| minilm | hybrid | 0.983 | 0.888 (0.838 to 0.933) | - | 0.992 | 0.875 (0.808 to 0.942) | - |
| qwen3 | dense | 0.987 | 0.925 (0.879 to 0.963) | +0.025 (-0.021 to +0.067), p=0.381 | 0.992 | 0.925 (0.867 to 0.975) | +0.092 (+0.033 to +0.158), p=0.016 |
| qwen3 | hybrid | 0.987 | 0.921 (0.871 to 0.958) | +0.033 (-0.008 to +0.075), p=0.211 | 0.992 | 0.908 (0.850 to 0.958) | +0.033 (-0.008 to +0.083), p=0.314 |
| qwen3-inst-resume | dense | 0.983 | 0.908 (0.850 to 0.958) | +0.008 (-0.046 to +0.058), p=0.884 | 0.992 | 0.883 (0.800 to 0.950) | +0.050 (-0.033 to +0.133), p=0.362 |
| qwen3-inst-resume | hybrid | 0.992 | 0.904 (0.858 to 0.946) | +0.017 (-0.029 to +0.067), p=0.636 | 0.992 | 0.900 (0.833 to 0.958) | +0.025 (-0.017 to +0.075), p=0.531 |
| qwen3-inst-req | dense | 0.983 | 0.887 (0.838 to 0.933) | -0.013 (-0.058 to +0.033), p=0.732 | 0.992 | 0.900 (0.842 to 0.950) | +0.067 (-0.000 to +0.142), p=0.135 |
| qwen3-inst-req | hybrid | 0.983 | 0.888 (0.821 to 0.946) | -0.000 (-0.038 to +0.038), p=1.000 | 0.992 | 0.892 (0.825 to 0.950) | +0.017 (-0.025 to +0.067), p=0.750 |

**End to end: top 10 after scoring, hybrid first cut, the shipped scorer.txt (its weights were fitted to MiniLM's cosines, so this row is not fair to another model)**

| Model | recall@10 | nDCG@10 | MRR strong | nDCG@10 vs MiniLM | nDCG@10 plain | nDCG@10 hard | hard vs MiniLM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.698 (0.642 to 0.754) | 0.843 (0.796 to 0.884) | 0.937 | - | 0.919 | 0.767 | - |
| qwen3 | 0.702 (0.644 to 0.756) | 0.800 (0.750 to 0.846) | 0.942 | -0.043 (-0.077 to -0.011), p=0.010 | 0.883 | 0.717 | -0.050 (-0.114 to +0.008), p=0.130 |
| qwen3-inst-resume | 0.760 (0.702 to 0.817) | 0.845 (0.801 to 0.884) | 0.944 | +0.002 (-0.035 to +0.040), p=0.937 | 0.909 | 0.780 | +0.013 (-0.054 to +0.084), p=0.738 |
| qwen3-inst-req | 0.746 (0.688 to 0.804) | 0.841 (0.794 to 0.883) | 0.965 | -0.002 (-0.032 to +0.026), p=0.881 | 0.906 | 0.776 | +0.009 (-0.048 to +0.059), p=0.763 |

**End to end, hybrid first cut, the scorer fitted again for each model (on the judged pairs of the 18 resumes that are not in the bench)**

| Model | recall@10 | nDCG@10 | MRR strong | nDCG@10 vs MiniLM | nDCG@10 plain | nDCG@10 hard | hard vs MiniLM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.717 (0.662 to 0.771) | 0.864 (0.828 to 0.897) | 0.958 | - | 0.926 | 0.801 | - |
| qwen3 | 0.760 (0.708 to 0.810) | 0.880 (0.848 to 0.909) | 0.979 | +0.017 (-0.003 to +0.037), p=0.111 | 0.933 | 0.828 | +0.027 (-0.010 to +0.064), p=0.185 |
| qwen3-inst-resume | 0.760 (0.704 to 0.815) | 0.879 (0.845 to 0.908) | 0.965 | +0.015 (-0.005 to +0.038), p=0.187 | 0.931 | 0.826 | +0.025 (-0.014 to +0.068), p=0.267 |
| qwen3-inst-req | 0.763 (0.710 to 0.812) | 0.882 (0.849 to 0.910) | 0.976 | +0.019 (-0.000 to +0.039), p=0.072 | 0.928 | 0.836 | +0.034 (+0.000 to +0.072), p=0.078 |

## 2. The scorer

The 237 hand-labelled lines are in the repo as numbers only (`data/scorer_train.tsv`), without their text, so they cannot be
embedded with another model. The README's test therefore exists for MiniLM only:

| 237 labelled lines, MiniLM | AUC | Right side of the 50% bar |
| :--- | :--- | :--- |
| Hand-tuned formula | 0.977 | 93.2% |
| Trained scorer, held-out posts (training rewritten in Python) | 0.989 (0.978 to 0.997) | 95.4% (92.4 to 97.9) |
| README | 0.989 | 95.4% |

The interval draws the 237 lines again; with six job posts, one over posts would be wider.

A stand-in, **not** the README's test: requirement lines of the recall bench, counted as met when the post is in the resume's own
track and not met when it is in another family (57270 lines, 2490 met). It asks "is this line from the right kind of job", which is
easier and noisier than "is this requirement met". Scorer trained with the repo's procedure, one family's resumes held out at a time.

| Model | AUC, trained scorer | vs MiniLM | AUC, best cosine alone | vs MiniLM |
| :--- | :--- | :--- | :--- | :--- |
| minilm | 0.873 (0.848 to 0.894) | - | 0.861 (0.838 to 0.881) | - |
| qwen3 | 0.896 (0.879 to 0.912) | +0.023 (+0.011 to +0.038), p<0.001 | 0.886 (0.870 to 0.902) | +0.026 (+0.012 to +0.040), p<0.001 |
| qwen3-inst-resume | 0.914 (0.897 to 0.929) | +0.041 (+0.030 to +0.054), p<0.001 | 0.906 (0.889 to 0.920) | +0.045 (+0.034 to +0.058), p<0.001 |
| qwen3-inst-req | 0.905 (0.888 to 0.922) | +0.033 (+0.020 to +0.046), p<0.001 | 0.897 (0.879 to 0.914) | +0.036 (+0.023 to +0.050), p<0.001 |

## 3. Agreement with the judge (1504 pairs, 66 resumes, claude-sonnet-5-5)

Spearman of the fit against the judge's score. Four scorers:

- **refit**: the scorer's five numbers fitted again for each model to the judge's scores, in 5 folds of whole resumes, so every resume is
  scored by a scorer that never saw it. This is the fair row.
- **shipped**: scorer.txt as it is. Its weights were fitted to MiniLM's cosines, so it is not fair to another model.
- **proxy**: the repo's logistic regression, trained for each model on the stand-in line labels of the other folds' resumes.
- **raw**: no scorer at all, the weighted mean of each requirement's best cosine.

"Non-trivial" is the README's 515 pairs (the shipped engine or the judge gives 35 or more), the same pairs for every model.

**Scorer: refit**

| Model | All 1,504 | vs MiniLM | Non-trivial (515) | vs MiniLM | Judge >= 35 | Same family | Adjacent | Far | Inside a resume, mean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.831 (0.809 to 0.851) | - | 0.441 (0.350 to 0.527) | - | 0.507 (0.419 to 0.590) | 0.665 (0.602 to 0.723) | 0.591 (0.519 to 0.654) | 0.556 (0.471 to 0.631) | 0.817 |
| qwen3 | 0.800 (0.777 to 0.823) | -0.031 (-0.048 to -0.014), p<0.001 | 0.449 (0.360 to 0.534) | +0.008 (-0.037 to +0.054), p=0.747 | 0.500 (0.412 to 0.583) | 0.609 (0.537 to 0.677) | 0.541 (0.455 to 0.610) | 0.407 (0.296 to 0.508) | 0.795 |
| qwen3-inst-resume | 0.829 (0.805 to 0.851) | -0.003 (-0.019 to +0.014), p=0.694 | 0.448 (0.360 to 0.534) | +0.007 (-0.047 to +0.066), p=0.816 | 0.504 (0.402 to 0.592) | 0.612 (0.541 to 0.679) | 0.528 (0.445 to 0.601) | 0.590 (0.516 to 0.656) | 0.795 |
| qwen3-inst-req | 0.826 (0.802 to 0.849) | -0.005 (-0.022 to +0.010), p=0.542 | 0.439 (0.344 to 0.533) | -0.002 (-0.037 to +0.035), p=0.916 | 0.496 (0.406 to 0.583) | 0.643 (0.566 to 0.712) | 0.563 (0.488 to 0.629) | 0.568 (0.489 to 0.638) | 0.828 |

**Scorer: shipped**

| Model | All 1,504 | vs MiniLM | Non-trivial (515) | vs MiniLM | Judge >= 35 | Same family | Adjacent | Far | Inside a resume, mean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.801 (0.777 to 0.823) | - | 0.396 (0.314 to 0.481) | - | 0.543 (0.457 to 0.617) | 0.655 (0.592 to 0.715) | 0.541 (0.468 to 0.607) | 0.508 (0.420 to 0.583) | 0.781 |
| qwen3 | 0.593 (0.543 to 0.645) | -0.208 (-0.250 to -0.165), p<0.001 | 0.237 (0.145 to 0.328) | -0.160 (-0.224 to -0.094), p<0.001 | 0.445 (0.365 to 0.522) | 0.428 (0.347 to 0.504) | 0.244 (0.137 to 0.335) | 0.169 (0.054 to 0.272) | 0.579 |
| qwen3-inst-resume | 0.740 (0.698 to 0.780) | -0.061 (-0.093 to -0.033), p<0.001 | 0.373 (0.283 to 0.460) | -0.023 (-0.093 to +0.050), p=0.469 | 0.525 (0.446 to 0.598) | 0.536 (0.459 to 0.605) | 0.351 (0.253 to 0.440) | 0.420 (0.311 to 0.513) | 0.683 |
| qwen3-inst-req | 0.735 (0.697 to 0.773) | -0.065 (-0.098 to -0.036), p<0.001 | 0.343 (0.249 to 0.437) | -0.054 (-0.106 to -0.002), p=0.044 | 0.502 (0.417 to 0.578) | 0.580 (0.498 to 0.655) | 0.400 (0.314 to 0.480) | 0.424 (0.321 to 0.511) | 0.726 |

**Scorer: proxy**

| Model | All 1,504 | vs MiniLM | Non-trivial (515) | vs MiniLM | Judge >= 35 | Same family | Adjacent | Far | Inside a resume, mean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.807 (0.784 to 0.829) | - | 0.403 (0.312 to 0.487) | - | 0.513 (0.430 to 0.585) | 0.636 (0.571 to 0.696) | 0.504 (0.433 to 0.567) | 0.538 (0.450 to 0.615) | 0.788 |
| qwen3 | 0.759 (0.729 to 0.787) | -0.049 (-0.071 to -0.025), p<0.001 | 0.417 (0.332 to 0.494) | +0.014 (-0.034 to +0.066), p=0.611 | 0.507 (0.429 to 0.577) | 0.579 (0.512 to 0.642) | 0.418 (0.315 to 0.506) | 0.348 (0.231 to 0.457) | 0.769 |
| qwen3-inst-resume | 0.811 (0.785 to 0.836) | +0.004 (-0.014 to +0.022), p=0.692 | 0.398 (0.308 to 0.484) | -0.005 (-0.065 to +0.060), p=0.828 | 0.479 (0.396 to 0.552) | 0.567 (0.494 to 0.635) | 0.429 (0.341 to 0.507) | 0.595 (0.528 to 0.656) | 0.778 |
| qwen3-inst-req | 0.797 (0.769 to 0.824) | -0.010 (-0.033 to +0.012), p=0.364 | 0.407 (0.314 to 0.496) | +0.004 (-0.041 to +0.050), p=0.864 | 0.494 (0.413 to 0.570) | 0.614 (0.540 to 0.678) | 0.456 (0.376 to 0.534) | 0.531 (0.451 to 0.606) | 0.808 |

**Scorer: raw**

| Model | All 1,504 | vs MiniLM | Non-trivial (515) | vs MiniLM | Judge >= 35 | Same family | Adjacent | Far | Inside a resume, mean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 0.787 (0.762 to 0.812) | - | 0.396 (0.313 to 0.476) | - | 0.524 (0.445 to 0.592) | 0.636 (0.572 to 0.693) | 0.435 (0.354 to 0.504) | 0.519 (0.428 to 0.599) | 0.771 |
| qwen3 | 0.715 (0.681 to 0.749) | -0.072 (-0.097 to -0.048), p<0.001 | 0.377 (0.293 to 0.458) | -0.019 (-0.070 to +0.029), p=0.411 | 0.487 (0.410 to 0.557) | 0.535 (0.463 to 0.602) | 0.287 (0.183 to 0.376) | 0.320 (0.201 to 0.441) | 0.717 |
| qwen3-inst-resume | 0.794 (0.762 to 0.822) | +0.007 (-0.015 to +0.028), p=0.533 | 0.422 (0.334 to 0.509) | +0.026 (-0.032 to +0.085), p=0.423 | 0.491 (0.405 to 0.566) | 0.563 (0.487 to 0.632) | 0.350 (0.249 to 0.436) | 0.577 (0.504 to 0.639) | 0.753 |
| qwen3-inst-req | 0.780 (0.747 to 0.810) | -0.007 (-0.032 to +0.018), p=0.613 | 0.399 (0.305 to 0.491) | +0.003 (-0.051 to +0.058), p=0.963 | 0.485 (0.404 to 0.562) | 0.611 (0.534 to 0.681) | 0.375 (0.286 to 0.459) | 0.526 (0.440 to 0.601) | 0.789 |

**Does the refit row depend on how it was fitted?** Spearman on all pairs, lowest to highest over 12 fits (three splits of the resumes, L2 penalty 0.01, 0.001, 0.0001 and 0):

| Model | Lowest | Highest |
| :--- | ---: | ---: |
| minilm | 0.826 | 0.833 |
| qwen3 | 0.787 | 0.803 |
| qwen3-inst-resume | 0.823 | 0.831 |
| qwen3-inst-req | 0.817 | 0.826 |
| qwen3@384 | 0.801 | 0.809 |
| qwen3@256 | 0.796 | 0.804 |
| qwen3-inst-resume@384 | 0.824 | 0.832 |
| qwen3-inst-resume@256 | 0.818 | 0.826 |
| qwen3-inst-req@384 | 0.836 | 0.843 |
| qwen3-inst-req@256 | 0.826 | 0.834 |

## 5. Shorter Qwen3 vectors (Matryoshka)

The first N numbers of the 1,024, scaled back to unit length. Hybrid first cut; end to end and judge with the scorer fitted again for each row.

| Model | dim | any@30 | strong@10 | nDCG@10 end to end | vs MiniLM | Line stand-in AUC | Judge, all pairs | vs MiniLM | Judge, non-trivial | vs MiniLM |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm | 384 | 0.935 | 0.933 | 0.864 | - | 0.873 | 0.831 | - | 0.441 | - |
| qwen3 | 1024 | 0.954 | 0.950 | 0.880 | +0.017 (-0.003 to +0.037), p=0.111 | 0.896 | 0.800 | -0.031 (-0.048 to -0.014), p<0.001 | 0.449 | +0.008 (-0.037 to +0.054), p=0.747 |
| qwen3-inst-resume | 1024 | 0.948 | 0.946 | 0.879 | +0.015 (-0.005 to +0.038), p=0.187 | 0.914 | 0.829 | -0.003 (-0.019 to +0.014), p=0.694 | 0.448 | +0.007 (-0.047 to +0.066), p=0.816 |
| qwen3-inst-req | 1024 | 0.935 | 0.942 | 0.882 | +0.019 (-0.000 to +0.039), p=0.072 | 0.905 | 0.826 | -0.005 (-0.022 to +0.010), p=0.542 | 0.439 | -0.002 (-0.037 to +0.035), p=0.916 |
| qwen3@384 | 384 | 0.942 | 0.942 | 0.879 | +0.016 (-0.006 to +0.039), p=0.195 | 0.905 | 0.809 | -0.022 (-0.037 to -0.007), p=0.003 | 0.441 | -0.000 (-0.044 to +0.045), p=0.966 |
| qwen3@256 | 256 | 0.944 | 0.950 | 0.879 | +0.015 (-0.002 to +0.036), p=0.129 | 0.904 | 0.804 | -0.028 (-0.042 to -0.013), p<0.001 | 0.436 | -0.005 (-0.052 to +0.041), p=0.782 |
| qwen3-inst-resume@384 | 384 | 0.935 | 0.946 | 0.878 | +0.014 (-0.005 to +0.036), p=0.206 | 0.915 | 0.830 | -0.002 (-0.018 to +0.015), p=0.828 | 0.433 | -0.008 (-0.062 to +0.051), p=0.801 |
| qwen3-inst-resume@256 | 256 | 0.933 | 0.942 | 0.880 | +0.017 (-0.001 to +0.037), p=0.095 | 0.909 | 0.823 | -0.008 (-0.024 to +0.007), p=0.300 | 0.429 | -0.012 (-0.069 to +0.047), p=0.688 |
| qwen3-inst-req@384 | 384 | 0.921 | 0.938 | 0.880 | +0.016 (-0.002 to +0.035), p=0.103 | 0.913 | 0.843 | +0.011 (-0.003 to +0.027), p=0.145 | 0.457 | +0.015 (-0.023 to +0.054), p=0.443 |
| qwen3-inst-req@256 | 256 | 0.917 | 0.933 | 0.880 | +0.017 (+0.001 to +0.034), p=0.055 | 0.910 | 0.834 | +0.002 (-0.013 to +0.018), p=0.720 | 0.450 | +0.009 (-0.029 to +0.050), p=0.620 |

## 6. A probe outside the engine's method: one embedding per whole resume and per whole post

Jobs ranked by the cosine of the two whole-text embeddings. No lines, no votes, no scorer. "vs the engine" is against the engine's own first cut
(MiniLM, line by line, the minilm rows of section 1). MiniLM stops reading at 256 tokens; Qwen3 reads the whole text.

| Whole-text model | any@30 | vs the engine (meaning only) | strong@10 | vs the engine | any@30 hard | vs the engine | nDCG@10 of this ranking | Judge Spearman, all | Judge, non-trivial |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| minilm, whole text (first 256 tokens) | 0.896 (0.846 to 0.940) | -0.044 (-0.083 to -0.008), p=0.028 | 0.883 (0.812 to 0.942) | -0.021 (-0.067 to +0.021), p=0.464 | 0.825 (0.746 to 0.896) | -0.075 (-0.146 to -0.013), p=0.053 | 0.809 (0.744 to 0.865) | 0.644 (0.601 to 0.687) | 0.272 (0.172 to 0.366) |
| qwen3, whole text | 0.942 (0.910 to 0.969) | +0.002 (-0.025 to +0.029), p=1.000 | 0.971 (0.942 to 0.992) | +0.067 (+0.025 to +0.117), p=0.008 | 0.904 (0.854 to 0.950) | +0.004 (-0.046 to +0.054), p=1.000 | 0.881 (0.849 to 0.909) | 0.760 (0.732 to 0.788) | 0.438 (0.348 to 0.522) |
| qwen3, whole text, instruction on the resume | 0.940 (0.906 to 0.969) | -0.000 (-0.033 to +0.031), p=1.000 | 0.963 (0.929 to 0.988) | +0.058 (+0.021 to +0.100), p=0.009 | 0.904 (0.846 to 0.950) | +0.004 (-0.054 to +0.062), p=1.000 | 0.875 (0.841 to 0.904) | 0.763 (0.733 to 0.792) | 0.429 (0.332 to 0.520) |

For reference, the engine's top 10 after line-by-line scoring has nDCG@10 0.843 and its fit has Spearman 0.801 (shipped scorer) with the judge.

