# Analysis of 10_fine_tuned_with_truth.jsonl

80 problems, 800 answers, 162 passed the tests.

## 1. Are the gains real? (bootstrap 95% confidence intervals)

Resampled the 80 problems 10,000 times (seed 42).

| Measure | Value | 95% CI | Share of resamples <= 0 |
| --- | ---: | ---: | ---: |
| Judge minus first answer (pass@1 points) | +7.50 | [+0.00, +15.00] | 3.5% |
| Judge minus random pick (pass@1 points) | +9.75 | [+4.13, +16.00] | 0.0% |
| Cohen's kappa | +0.58 | [+0.45, +0.70] | 0.0% |

If a CI includes 0, that gain is not statistically reliable with this many problems.

## 2. What fools the judge? (answers it called correct that failed)

114 false positives.

| Type | Count | Share |
| --- | ---: | ---: |
| Other compile error | 79 | 69% |
| Renamed the method (signature not kept) | 19 | 17% |
| Compiles but wrong result or crash | 16 | 14% |

Judge's pick failed on 56 problems: on 51 of them no answer passed (nothing to pick), on 5 a passing answer existed but the judge chose another.

## 3. Does the judge's confidence rank answers well?

ROC-AUC = 0.913 (0.5 = random ranking, 1.0 = every passing answer scored above every failing one).

| Say 'correct' when P(correct) >= | Said correct | Accuracy | Precision | Recall | Kappa |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 258 | 83.5% | 55.8% | 88.9% | 0.582 |
| 0.60 | 258 | 83.5% | 55.8% | 88.9% | 0.582 |
| 0.70 | 254 | 84.0% | 56.7% | 88.9% | 0.591 |
| 0.80 | 252 | 84.0% | 56.7% | 88.3% | 0.590 |
| 0.85 | 250 | 84.2% | 57.2% | 88.3% | 0.595 |
| 0.90 | 247 | 84.6% | 57.9% | 88.3% | 0.602 |

Pass@1 selection only uses the ranking, so the threshold does not change pass@1.
