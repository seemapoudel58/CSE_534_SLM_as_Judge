# Analysis of 10_base_with_truth.jsonl

80 problems, 800 answers, 162 passed the tests.

## 1. Are the gains real? (bootstrap 95% confidence intervals)

Resampled the 80 problems 10,000 times (seed 42).

| Measure | Value | 95% CI | Share of resamples <= 0 |
| --- | ---: | ---: | ---: |
| Judge minus first answer (pass@1 points) | +5.00 | [-3.75, +13.75] | 15.8% |
| Judge minus random pick (pass@1 points) | +7.25 | [+1.87, +12.88] | 0.3% |
| Cohen's kappa | +0.10 | [+0.05, +0.15] | 0.0% |

If a CI includes 0, that gain is not statistically reliable with this many problems.

## 2. What fools the judge? (answers it called correct that failed)

483 false positives.

| Type | Count | Share |
| --- | ---: | ---: |
| Other compile error | 269 | 56% |
| Compiles but wrong result or crash | 127 | 26% |
| Wrapped in an extra class or main method | 63 | 13% |
| Renamed the method (signature not kept) | 23 | 5% |
| Timed out | 1 | 0% |

Judge's pick failed on 58 problems: on 51 of them no answer passed (nothing to pick), on 7 a passing answer existed but the judge chose another.

## 3. Does the judge's confidence rank answers well?

ROC-AUC = 0.760 (0.5 = random ranking, 1.0 = every passing answer scored above every failing one).

| Say 'correct' when P(correct) >= | Said correct | Accuracy | Precision | Recall | Kappa |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 641 | 38.4% | 24.2% | 95.7% | 0.093 |
| 0.60 | 530 | 49.8% | 27.4% | 89.5% | 0.158 |
| 0.70 | 407 | 62.4% | 32.9% | 82.7% | 0.255 |
| 0.80 | 209 | 74.9% | 40.7% | 52.5% | 0.298 |
| 0.85 | 102 | 79.2% | 48.0% | 30.2% | 0.255 |
| 0.90 | 17 | 79.9% | 52.9% | 5.6% | 0.065 |

Pass@1 selection only uses the ranking, so the threshold does not change pass@1.
