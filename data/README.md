# Checking the reported numbers

Run `python3 verify_results.py` from the repository root. The script checks the group means, paired differences, 95% intervals and listener counts. It exits with a nonzero status if a check fails. It uses saved participant summaries and does not train decoders or choose swaps.

## Test 6 · Worst swap in 52 listeners

[Download the listener table](test6_listeners.csv) · [Original analysis](../programs/validation/52-listeners/listeners.py)

For each listener and weighting rule, the analysis found the two-pair replacement that changed the most decisions on one half of the EEG windows. It measured that replacement on the other half, then exchanged the halves. The rates average both directions over 1,000 splits. Each rule could select a different worst swap.

| Column | Meaning |
|---|---|
| `task` | Four talkers ([Zenodo 10803261](https://doi.org/10.5281/zenodo.10803261), 16 listeners) or two talkers ([OpenNeuro ds004015 v1.0.2](https://doi.org/10.18112/openneuro.ds004015.v1.0.2), 36 listeners). |
| `row_id` | An anonymous row label assigned after sorting by the difference within each task. F and T identify the tasks. These labels do not encode the source identifiers. |
| `equal_pct` | Percentage of held-out windows in which the winning candidate changed with equal subset weights. |
| `random_pct` | The same rate averaged over 40 draws of random weights. |
| `random_minus_equal_pp` | Random minus equal, in percentage points (pp). Positive values favor equal weights. |

The four-talker study used the same laboratory and speech as the earlier four-talker dataset. Some listeners may have taken part in both studies.

The table contains only these five fields. Rates are rounded to four decimal places before subtraction. Neither the original participant identifiers nor individual windows are included.

| Task | Mean difference (pp) | Listeners with fewer changes under equal weights |
|---|---:|---:|
| Four talkers | +1.54 | 12/16 |
| Two talkers | +1.64 | 27/36 |
| Both datasets, equally weighted | **+1.59** | **39/52** |

Table II reports **random minus equal**, +1.59 pp (95% CI +0.88 to +2.30). The “Worst swap, held out” row of Table S33 reports **equal minus random**, −1.59 pp (−2.30 to −0.88). Reversing the subtraction reverses the signs and the order of the interval endpoints. The outcome counts all changes of winner, including changes between two wrong answers.

## Test 1 · Weighting and risk

[Participant summaries](../figures/data/learned.csv) · [Original analysis](../programs/weighting/learned-weights/run.py)

Use the two-talker rows with `version=own` (15 listeners) and the motor imagery rows with `version=all` (9 participants). The four-talker data informed the design of this test and are excluded from it.

- **Figure 2c.** Run `python3 verify_slopes.py` from the repository root to reconstruct both slopes from [score moments, position weights and counts of changed decisions](slopes/README.md). For a shorter check, `verify_results.py` averages the archived `slope_expected` and `slope_arbitrary` columns separately within each dataset. Both datasets give 0.59 predicted and 0.58 observed to two decimal places. The column `slope_learned` describes a different comparison.
- **Table II.** For each person, subtract `changed_worst_equal` from `changed_worst_learned`. The mean difference is +0.26 pp (95% CI −0.51 to +1.03).

For the slopes, each subset divides its weight equally among its electrode pairs. Average the weight share of the outgoing pairs in the old layout and the incoming pairs in the new one. Subtract the share under equal weights to obtain the extra weight. A slope of 0.59 means that one extra percentage point of weight predicts a 0.59 percentage point increase in the decision change rate, to first order.

## Paired intervals in both tests

First take the difference within each participant. Then average the two dataset means with equal weights, regardless of dataset size. With sample variance `s²` of the paired differences and sample size `n` in each dataset, its contribution to the variance of the estimate is `v = s² / (4n)`.

The standard error is `sqrt(v1 + v2)`. The pointwise 95% interval uses the 97.5th percentile of Student's t distribution with Welch–Satterthwaite degrees of freedom, `(v1 + v2)² / (v1²/(n1−1) + v2²/(n2−1))`. The [verification script](../verify_results.py) computes that percentile numerically with Python's standard library.
