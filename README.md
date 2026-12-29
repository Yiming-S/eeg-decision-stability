# EEG decision stability

**How should a decoder combine sensor measurements when it does not know which pair will fail?** If the device remembers which pairs were active at the start, it can give more weight to measurements that survive the first replacement.

[Check the results](#check-the-results) · [The two theorems](#what-the-two-theorems-say) · [Program guide](programs/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/overview-dark.svg">
  <img src="figures/overview.svg" width="880" alt="The same EEG window is decoded twice. With the first set of electrodes the decoder chooses talker A, which is correct. After two of the eight electrode pairs fail and two spare pairs take over, it chooses talker C, which is wrong.">
</picture>

<sub>Illustration with example scores. Each mark is a left–right pair of contacts.</sub>

The decision can be which talker a person listens to, or which movement a person imagines. Even with the averaging described below, replacing two pairs changed 16% to 24% of the decisions in three public datasets.

This repository contains the seven earlier tests and selected verification data for *Decision Stability under Sensor Replacement: Minimax Bounds and Weight Design* by [Yiming Shen](https://orcid.org/0009-0004-6282-3755), University of Massachusetts Boston. [Find a result in the current manuscript](#manuscript-guide).

## The idea

In the example above, eight working pairs give 70 subsets of four pairs each. Each subset's decoder scores every talker. The device selects the talker with the highest weighted average. When two pairs are replaced, 15 subsets keep exactly the same scores. How much weight should each subset carry?

## What the two theorems say

Both layouts decode the same time window. A subset present in both gives the same scores in each. The two theorems differ in what can vary and what the rule must protect.

**Theorem 1 · Scores.** Consider subsets of size $k$ among $m$ active positions. When $d$ positions are replaced uniformly, equal weighting bounds the mean squared change in the fused score by $d(k/m)^2$ times the mean squared change under a single replacement within a subset. No deterministic rule can improve this worst-case factor over score tables if it reads only the current layout’s subset scores and reproduces constant inputs. This includes nonlinear rules.

**Theorem 2 · Decisions.** A small score change can put a different talker first. Under the Gaussian model with independent interactions, interchangeable positions and independent, equal-variance candidate noise, equal weighting minimizes the largest probability of a change of winner over all layout pairs. This comparison covers fixed linear rules whose weights sum to one. The guarantee for the loss rate among each rule’s own correct starts requires the additional conditions in Theorem 2(b).

**A known starting layout · Corollary 2.** A rule protecting just the first replacement can discount each incoming pair. With a factor of ½ per spare, a subset containing two spares receives a factor of ¼ before normalization. In the example above, the 15 unchanged subsets carry 38.71% of the weight, up from 21.43%. The bound for a finite discount concerns noise correlation. The decision and accuracy effects below come from offline EEG comparisons on complete windows.

**Which swaps become riskier?** Proposition 1 predicts how small changes in position weights redistribute risk across swaps. The model and the measured slopes below use the same windows. Units are percentage points of additional decision changes per percentage point of extra weight on the replaced pairs.

| Risk slope (Figure 4b) | Two talkers | Motor imagery |
|---|---:|---:|
| Predicted from equal-weight scores | **0.59** | **0.59** |
| Observed with assigned position weights | **0.58** | **0.58** |

These are group means. The correlations across participants were 0.56 in Ear-SAAD and 0.99 in motor imagery. [Reconstruct Figure 4b from score moments and change counts](data/slopes/README.md).

## Manuscript guide

The programs, figure scripts and data guides keep the labels used in *Stability of EEG Decoder Decisions When Electrodes Fail and Recover*. The table links those labels to the current manuscript.

| Earlier label or file | Current location | What to check |
|---|---|---|
| Theorem 1 | Supplement S1.1 | Convex loss over sensor assignments and replacements for fixed linear rules. |
| Supplement S1.3–S1.6 | Theorem 1 and S1.3–S1.6 | Sharp bound on squared score changes, including the nonlinear lower bound. |
| Theorem 2 | Theorem 2 and S4.1–S4.4 | Worst probability of a decision change under the Gaussian model. |
| Figure 2b / [fifths.csv](figures/data/fifths.csv) | Figure 4a, S5.3 | Changes grouped by the weight on replaced pairs. |
| Figure 2c / [slope inputs](data/slopes/README.md) | Figure 4b, S5.3 | Model and measured slopes. The script and input guide retain the earlier label. |
| Figure 3a–b / [spares.csv](figures/data/spares.csv) | Table 3, Table S19 and S5.4 | Four ways to weight spares. Figure 4c summarizes the half-weight comparison across the two attention datasets and includes losses from common correct starts. |
| Tests 1 and 6 | Tables S16 and S33 | Held-out risk for the swap selected separately for each person and rule. |

The two follow-ups use archived scores. The electronic supplement to the current manuscript contains the training and participant summaries for optimized weights (Figure 3, S12) and forecasting and spare selection (Figure 5, S13). Table 2 summarizes both. The files support checks of the reported contrasts and intervals without refitting decoders.

### Figure 4c and Table 3

Use [spares.csv](figures/data/spares.csv), also included in the electronic supplement. Select `situation = any start` with `four-talker / original` (NEMAR, 16 listeners) or `two-talker / own` (Ear-SAAD, 15 listeners). These are the “Four, original” and “Two, separate” rows of Table S19.

1. Pair rows by `dataset`, `version` and `person`. Subtract `equal` from `spares half` for `changed`, `lost` and `after`. The rules share the initial decision. The three rates measure all decision changes, losses among correct starts and post-swap accuracy.
2. Average each difference within each dataset, then give the two means equal weight. The pointwise 95% intervals use Welch degrees of freedom.

| Figure 4c · Half weight minus equal | Difference (pp) | 95% interval (pp) |
|---|---:|---:|
| Decision changes | −2.26 | −2.52 to −2.00 |
| Correct starts lost | −1.76 | −2.13 to −1.39 |
| Post-swap accuracy | −0.17 | −0.28 to −0.05 |

For Table 3, keep each cohort separate and compare `spares x0.75`, `spares half`, `spares x0.25` and `spares ignored` with `equal` for `changed` and `after`. Half weight was the prespecified primary comparison. The [overlapping-window replay](programs/recovery/overlapping-windows/README.md) used a different rule for newly active pairs.

## Check the results

Both checks run offline with Python 3.8 or later and its standard library. Run them from the repository root.

```bash
python3 verify_slopes.py
python3 verify_results.py
```

**Figure 4b.** [verify_slopes.py](verify_slopes.py) computes the prediction from the mean target lead and five score covariances per participant. It computes the observed slope separately from assigned weights and counts of changed decisions. Only then does it check all 24 pairs of slopes against the figure data. Run `python3 verify_slopes.py --inputs-only` to use just the [three input tables](data/slopes/README.md).

**Selected high-risk swaps.** [verify_results.py](verify_results.py) recomputes the group means and 95% intervals from the [test 1 summaries](figures/data/learned.csv) and [52 anonymous listener summaries](data/test6_listeners.csv).

| Held-out selected swap, two pairs replaced | Difference in decision change rate | 95% CI |
|---|---:|---:|
| Test 1 · Learned minus equal weights | +0.26 pp | −0.51 to +1.03 |
| Test 6 · Random minus equal weights | **+1.59 pp** | **+0.88 to +2.30** |

The outcome is how often the decision changes, whether or not it was correct. Positive differences mean fewer changes with equal weights. In test 6, **39 of 52 listeners** had fewer changes (12 of 16 with four talkers and 27 of 36 with two). The two datasets carry equal weight. Test 1 used two other datasets and found no statistically significant difference between learned and equal weights on this measure.

[Data guide for the two checks](data/README.md). Test 6 reports random minus equal here. Table S33 reports equal minus random, so the signs and interval endpoints reverse.

## What the article shows

- **Averaging and accuracy.** In exploratory single-window comparisons, averaging changed fewer decisions than a joint decoder in two of three tasks. The reductions were 3.8 and 1.6 percentage points for two talkers and 7.5 and 8.4 for motor imagery across the two analyses. Motor imagery accuracy was about two points lower in the primary analysis. The four-talker comparison was inconclusive.
- **Recovery and smoothing.** With overlapping windows, most switches came from new EEG. In exploratory replays with a fixed target, exponential smoothing with a time constant of one quarter of a window cut these switches by 78% for two talkers and 59% for motor imagery. Waiting for the two layouts to agree before restoring a pair saved about 0.2 switches per night without smoothing. After smoothing, the largest estimated additional saving was 0.032 per night. The delay in following a new target remains untested.

All analyses were offline. The five task datasets contributed 92 participant records. The failure traces came from other people over two series of 17 and 79 nights.

## The seven tests

| Test | Question | Current supplement |
|:-:|---|:-:|
| 1 | [Do learned weights protect a selected high-risk swap?](programs/weighting/learned-weights/run.py) | S5.3 |
| 2 | [How should a decoder weight spare pairs?](programs/weighting/reliability-and-spares/run.py) | S5.4 |
| 3 | [What happens when we replay failures from 17 nights?](programs/validation/ceegrid-17-nights/replay.py) | S14.1 |
| 4 | [When should a recovered pair return?](programs/recovery/delayed-return/waiting.py) | S14.2 |
| 5 | [Do the rules hold over 79 nights at home?](programs/validation/eesm19-79-nights/home.py) | S14.3 |
| 6 | [Do the findings hold in two additional datasets?](programs/validation/52-listeners/listeners.py) | S14.4 |
| 7 | [Does waiting for agreement help when windows overlap?](programs/recovery/overlapping-windows/overlap.py) | S14.6 |

[All programs by research question](programs/README.md) · [Table S36 output labels](programs/recovery/overlapping-windows/README.md)

Each test's protocol, program and criteria were fixed before its mean effects were seen. [checksums.csv](checksums.csv) lists the original SHA-256 values and times (author's clock). The protocols are available from the author. The verification scripts, slope inputs and listener summary were added after submission.

## Run it

To redraw the ten figures from the earlier manuscript and its supplement, use the archived [figure data](figures/data), Python 3 and LaTeX with TikZ and newtx. The current manuscript has its own plotting script in the source archive.

```bash
python3 figures/draw.py
```

The [program guide](programs/README.md) groups the analyses by research question. The scripts still refer to the original dated folders in [checksums.csv](checksums.csv). The [folder map](programs/paths.csv) connects each original name to its current location.

Run `python3 restore_paths.py --check` to verify all 26 scripts without copying them. The following command recreates the [original directory structure](programs/README.md#restore-the-original-folders) in a new folder.

```bash
python3 restore_paths.py ../original-programs
```

Full analyses require the recordings, local path settings and earlier outputs. You can [check the reported results](#check-the-results) directly from the summaries.

<details>
<summary><b>Public recordings</b></summary>

| Recordings | Used | For | Source |
|---|---|---|---|
| Four-talker attention | 16&nbsp;people | main analyses | [NEMAR nm001182](https://doi.org/10.82901/nemar.nm001182), [speech envelopes](https://github.com/shirleyyan0120/BDandNBDcode-IS25/tree/7d12d94356242136c1296e82001b5430906b7532/interspeech/Ear_EEG/analysis/matlab/code_env) |
| Two-talker attention (Ear-SAAD) | 15&nbsp;people | main analyses | [Zenodo 16536441](https://doi.org/10.5281/zenodo.16536441) |
| Motor imagery (BCI Competition IV 2a) | 9&nbsp;people | main analyses | [bbci.de](https://www.bbci.de/competition/iv/) |
| Four-talker attention | 16&nbsp;people | test 6 | [Zenodo 10803261](https://doi.org/10.5281/zenodo.10803261) |
| Two-talker attention | 36&nbsp;people | test 6 | [OpenNeuro ds004015](https://doi.org/10.18112/openneuro.ds004015.v1.0.2) |
| Sleep, electrodes around the ears | 17&nbsp;nights | recorded failures | [OpenNeuro ds005207](https://doi.org/10.18112/openneuro.ds005207.v1.0.0) |
| Sleep at home, electrodes in the ears | 79&nbsp;nights | recorded failures | [OpenNeuro ds005185](https://doi.org/10.18112/openneuro.ds005185.v1.0.2) |

</details>

## Cite

Please use "Cite this repository" in the sidebar. License: [GPL-3.0-only](LICENSE).
