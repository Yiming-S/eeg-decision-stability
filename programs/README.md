# EEG analyses by question

For the numbers in the paper, start with [the summary tables and verification script](../data/README.md). For the original analysis code, follow the question below. The dated paths are part of the [checksum record](../checksums.csv). Several programs also look up earlier inputs by those paths.

## The seven prespecified tests

| Test | Question | Analysis code | Supplement |
|---:|---|---|---|
| 1 | What happens when heavily weighted electrodes fail? | [Learned weights and the worst swap](2026-12-23-learned-weights-worst-swap/run.py) | S10.8 |
| 2 | Can known failure rates or spare locations guide weighting? | [Reliability and spare pairs](2026-12-23-reliability-weights/run.py) | S10.9 |
| 3 | How often do contacts fail overnight? | [Extract failures from 17 nights](2026-12-23-real-nights/nights.py) · [Replay the failures](2026-12-23-real-nights/replay.py) | S10.10 |
| 4 | When should a recovered pair rejoin the decoder? | [Compare return policies](2026-12-23-when-to-change/waiting.py) | S10.11 |
| 5 | Do the results hold during sleep at home? | [Replay 79 nights](2026-12-23-home-nights/home.py) | S10.12 |
| 6 | Do the rules hold in two additional listening datasets? | [Evaluate 52 listeners](2026-12-23-new-listeners/listeners.py) · [Listener summaries](../data/test6_listeners.csv) | S10.13 |
| 7 | Does waiting for agreement help with overlapping windows? | [Overlapping windows](2026-12-24-overlapping-windows/overlap.py) · [How to read Tables S35 and S36](2026-12-24-overlapping-windows/README.md) | S10.15 |

## From scores to decisions

- **How often does the winner change?** [Motor imagery](2026-12-22-bci2a-decision-stability/run.py) · [Two-talker attention](2026-12-22-earsaad-formula-test/run.py) · [Probability calculation](2026-12-22-earsaad-formula-test/core.py)
- **Can the model predict the worst swap?** [Common score correlation](2026-12-25-worst-swap-model/worst_swap.py) · [Correlation for each swap](2026-12-25-worst-swap-own-correlation/own_correlation.py)
- **Does the split between windows matter?** [Keep whole recordings together](2026-12-24-smoothing-dropout-sensitivity/halves.py)
- **What if electrodes have different noise levels or candidates are correlated?** [Model assumptions](2026-12-24-smoothing-dropout-sensitivity/sensitivity.py)

## Decoder comparisons

- **Subset averaging versus a tuned joint decoder.** [Four talkers](2026-12-22-nemar-joint-tuning/run.py) · [Two talkers](2026-12-22-earsaad-joint-tuning/run.py) · [Motor imagery](2026-12-22-bci2a-joint-tuning/run.py)
- **One decoder for all layouts.** [Train with missing pairs](2026-12-24-smoothing-dropout-sensitivity/dropout.py)
- **One pair replaced.** [Compare tuned decoders](2026-12-25-one-pair-replaced/one_pair.py)
- **Weighting by noise measured in each window.** [Noise estimates and tuned comparisons](2026-12-25-score-smoothing-noise-weights/noise_weights.py)

## Recovery and smoothing

- **Return only when both layouts agree.** [Single-window decisions](2026-12-24-return-when-agreed/agree.py)
- **Wait for repeated decisions.** [Holding the output](2026-12-24-smoothing-dropout-sensitivity/smoothing.py)
- **Average scores over time.** [Exponential smoothing and shorter windows](2026-12-25-score-smoothing-noise-weights/score_smoothing.py)

Shared routines for [the sensitivity analyses](2026-12-24-smoothing-dropout-sensitivity/shared.py) and [the score and noise analyses](2026-12-25-score-smoothing-noise-weights/shared.py) support the scripts above.

## Inputs

The original programs use [public recordings](../README.md#run-it), local protocol and file manifests, and saved outputs from earlier analyses. For example, test 6 checks its input files against `lock.json` and reads previously prepared speech envelopes and overnight contact states. These files are outside the public repository. The author can provide protocols and other results on request.

To check the reported means and confidence intervals from the public summaries alone, run `python3 verify_results.py` from the repository root.
