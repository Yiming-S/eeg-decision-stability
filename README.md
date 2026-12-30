# EEG decision stability

**Two devices now use the same electrode pairs. One just added A and the other just added B. Should they weight A and B alike?** Even if A and B are equally reliable, the two devices can preserve different subsets of their previous scores.

[Check the results](#check-the-results) · [The three theorems](#what-the-three-theorems-say) · [Program guide](programs/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/overview-dark.svg">
  <img src="figures/overview.svg" width="880" alt="The same EEG window is decoded twice. With the first set of electrodes the decoder chooses talker A, which is correct. After two of the eight electrode pairs fail and two spare pairs take over, it chooses talker C, which is wrong.">
</picture>

<sub>Illustration with example scores. Each mark is a left–right pair of contacts.</sub>

The decision can be which talker a person listens to, or which movement a person imagines. Even with the averaging described below, replacing two pairs changed 16% to 24% of the decisions in three public datasets.

This repository contains the seven earlier tests and selected verification data for *Decision Stability under Sensor Replacement: Minimax Bounds and the Value of History* by [Yiming Shen](https://orcid.org/0009-0004-6282-3755), University of Massachusetts Boston. [Find a result in the current manuscript](#manuscript-guide).

## The idea

In the example above, eight working pairs give 70 subsets of four pairs each. Each subset's decoder scores every talker. The device selects the talker with the highest weighted average. When two pairs are replaced, 15 subsets keep exactly the same scores. How much weight should each subset carry?

## What the three theorems say

Both layouts decode the same EEG window. The first two results concern rules that use the current layout. The third asks how much knowing earlier layouts can help.

**Theorem 1 · Scores.** Consider subsets of size $k$ among $m$ active positions. When $d$ positions are replaced uniformly, equal weighting bounds the mean squared change in the fused score by $d(k/m)^2$ times the mean squared change under a single replacement within a subset. No deterministic rule can improve this worst-case factor over score tables if it reads only the current layout’s subset scores and reproduces constant inputs. This includes nonlinear rules.

**Theorem 2 · Decisions.** A small score change can put a different talker first. Under the Gaussian model with independent interactions, interchangeable positions and independent, equal-variance candidate noise, equal weighting minimizes the largest probability of a change of winner over all layout pairs. This comparison covers fixed linear rules whose weights sum to one. The guarantee for the loss rate among each rule’s own correct starts requires the additional conditions in Theorem 2(b).

**Theorem 3 · The value of history.** Under the Gaussian model in Theorem 2, knowing the starting layout can strictly lower the worst first-swap risk exactly when at least one effect or interaction among the retained sensors has positive variance. For any number of candidates and arbitrary candidate means, layout history can reduce the worst next-swap risk relative to equal weighting by at most $1-1/\sqrt{2}$ (about **29.29%**). This is a sharp limit across models and layout sizes for linear weights that sum to one, depend only on layout history and stay fixed across candidates and windows. It excludes rules that use past scores or decisions.

**How the bound works.** Give each candidate a fixed mean and a pair of standard Gaussian noise terms with correlation $r$, one term per decision. The pairs are independent across candidates. Let $D(r)$ be the probability that the winner changes. Lemma 1 gives $D(r)>\sqrt{1+r^2}\,D(r^2)/(1+r)$ for $0<r<1$. Section 5.2 connects this inequality to the worst next swap. Supplement S4.3 gives the proof and comparison with Borell’s inequality.

**First swap · Corollary 2.** A device can downweight each subset once per incoming pair. With a factor of ½ per spare, a subset containing two spares receives a factor of ¼ before normalization. In the example above, the 15 unchanged subsets carry 38.71% of the weight, up from 21.43%. The bound for a finite discount concerns noise correlation. The decision and accuracy effects below come from offline EEG comparisons on complete windows.

**Which swaps become riskier?** Proposition 1 predicts how small changes in position weights redistribute risk across swaps. The model and the measured slopes below use the same windows. Units are percentage points of additional decision changes per percentage point of extra weight on the replaced pairs.

| Risk slope (Figure 4b) | Two talkers | Motor imagery |
|---|---:|---:|
| Predicted from equal-weight scores | **0.59** | **0.59** |
| Observed with assigned position weights | **0.58** | **0.58** |

These are group means. The correlations across participants were 0.56 in Ear-SAAD and 0.99 in motor imagery. [Reconstruct Figure 4b from score moments and change counts](data/slopes/README.md).

## Manuscript guide

The original programs, figure scripts and data guides retain labels from *Stability of EEG Decoder Decisions When Electrodes Fail and Recover*. The table links those labels to the current manuscript.

| Earlier label or file | Current location | What to check |
|---|---|---|
| Theorem 1 | Supplement S1.1 | Convex loss over sensor assignments and replacements for fixed linear rules. |
| Supplement S1.3–S1.6 | Theorem 1 and S1.3–S1.6 | Sharp bound on squared score changes, including the nonlinear lower bound. |
| Theorem 2 | Theorem 2 and S4.1–S4.4 | Worst probability of a decision change under the Gaussian model. |
| Figure 2b / [fifths.csv](figures/data/fifths.csv) | Figure 4a, S5.3 | Changes grouped by the weight on replaced pairs. |
| Figure 2c / [slope inputs](data/slopes/README.md) | Figure 4b, S5.3 | Model and measured slopes. The script and input guide retain the earlier label. |
| Figure 3a–b / [spares.csv](figures/data/spares.csv) | Table 3, Table S19 and S5.4 | Four ways to weight spares. Figure 4c summarizes the half-weight comparison across the two attention datasets and includes losses from common correct starts. |
| Table II · Tests 1 and 6 | Tables S16 and S33 | Held-out risk for the swap selected separately for each person and rule. |

### Where to find the electronic data

The manuscript’s supplementary data archive contains the following files. Extract it and open `additional-data/index.html` for the numbered tables and figures. The archive’s `README.txt` explains how to check the estimates without refitting the decoders.

| Manuscript result | Supplementary data | What to check |
|---|---|---|
| Figure 3 and Table 2 · Weight design | Section S12, Tables S50–S52, `optimized-weights.csv` | Figure 3 evaluates a selected high-risk swap on held-out windows. Table 2 weights motor imagery and Ear-SAAD equally and reports average changes, losses from starts correct under all four rules, and accuracy. |
| Figure 4c–d · First two-pair swap | Section S5.4, `spares.csv`, `first-swap-transitions.csv`, `cost-ratios.csv` | Fewer correct decisions lost and fewer errors corrected. The cost comparison uses both changes per 1,000 window–swap pairs. |
| Table 3 · Model rows | Section S5.4, `history-limit.csv` | Compare the numerical search with the analytic bound. The search has no certificate of global optimality. |
| Figure 5a–c · Two successive single-pair swaps | Section S5.4, `replacement-history.csv`, `figure-5.csv` | Compare a previously unused pair with a returning pair on the same second swap. These exploratory replays measured decision changes only. |
| Figure 5d · How long to discount a pair | Sections S5.4 and S14.1, `figure-5d.csv`, `surrey-contrasts.csv` | Compare the latest arrivals with all arrivals in both settings. Positive differences favor keeping each discount until departure. |
| Table S21 · Primary Surrey comparison | Section S14.1, `figure-5.csv` (archived rows marked d) | Latest arrivals minus original spares, −0.68 pp [−1.06, −0.29]. This uses a different reference from Figure 5d. |
| Figure S7 · Risk forecasts and spare selection | Section S13, Tables S53–S55, `replacement-risk.csv`, `decision-tests.csv` | Forecast single-pair risk for 36 Oldenburg listeners and evaluate spare choices on the last segment. |

**Figure 5d.** The [Surrey program](programs/validation/ceegrid-17-nights/replay.py) calls the three rules `spares` (outside the initial layout), `newcomers` (added at the latest change) and `late` (all arrivals, including returns, until departure). The second-swap table calls the last rule `arrivals`. For that swap its weights coincide with `spares` when the second incoming pair was unused. For each participant, use one history in `replacement-history.csv` and subtract the `arrivals` change rate from `newcomers`. For Surrey use analysis 1, `changed`, `newcomers` minus `late` in `surrey-contrasts.csv`. Both files are in the manuscript’s electronic supplement.

| Change rate, latest minus all arrivals (pp) | Matched second swap | Surrey replay |
|---|---:|---:|
| NEMAR | +0.35 | −0.44 |
| Motor imagery | +0.18 | −0.41 |
| Ear-SAAD | +0.17 | −0.31 |

The fixed second-swap comparison was exploratory. In Surrey, the protocol listed the two comparisons involving `late` as descriptive before replay. Neither entered the three primary Holm tests. Giving the two attention tasks equal weight yields −0.38 pp (pointwise 95% CI −0.59 to −0.17) for latest minus all, and −0.32 pp (−0.50 to −0.15) with the second scores. The intervals account for participants and shared nights (16 eligible nights for NEMAR, 15 for Ear-SAAD). Motor imagery is separate.

**Table S13** belongs to Section S5.1. The variance shares include the mean target lead. The fitted model removes that lead from the noise estimate and enters it separately as a mean.

### Figure 4c and Table 3

Use [spares.csv](figures/data/spares.csv), also included in the electronic supplement. Select `situation = any start` with `four-talker / original` (NEMAR, 16 listeners) or `two-talker / own` (Ear-SAAD, 15 listeners). These are the “Four, original” and “Two, separate” rows of Table S19.

1. Pair rows by `dataset`, `version` and `person`. Subtract `equal` from `spares half` for `changed`, `lost` and `after`. The rules share the initial decision. The three rates measure all decision changes, losses among correct starts and post-swap accuracy.
2. Average each difference within each dataset, then give the two means equal weight. The pointwise 95% intervals use Welch degrees of freedom.

| Figure 4c · Half weight minus equal | Difference (pp) | 95% interval (pp) |
|---|---:|---:|
| Decision changes | −2.26 | −2.52 to −2.00 |
| Correct starts lost | −1.76 | −2.13 to −1.39 |
| Post-swap accuracy | −0.17 | −0.28 to −0.05 |

For Table 3, keep each cohort separate and compare `spares x0.75`, `spares half`, `spares x0.25` and `spares ignored` with `equal` for `changed` and `after`. Half weight was the prespecified primary comparison in the two attention tasks. The discounts start from equal weights. The noise and joint-decoder rows use each method’s own starting decisions. The [noise reference](programs/sensitivity/smoothing-and-weighting/noise_weights.py) uses all candidate contacts, including those outside the active layout. The [overlapping-window replay](programs/recovery/overlapping-windows/README.md) used a different rule for newly active pairs.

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

The outcome is how often the decision changes, whether or not it was correct. Positive differences mean fewer changes with equal weights. In test 6, **39 of 52 listener records** showed fewer changes with equal weighting (12 of 16 with four talkers and 27 of 36 with two). The two datasets carry equal weight. Test 1 used two other datasets and found no statistically significant difference between learned and equal weights on this measure.

[Data guide for the two checks](data/README.md). Test 6 reports random minus equal here. Table S33 reports equal minus random, so the signs and interval endpoints reverse.

## What the article shows

- **Replacement history.** At the second swap, keeping the original spare labels reduced changes relative to equal weighting for all 40 participants when an unused pair entered. When a pair returned, changes increased for 39 of 40. Keeping each discount until departure avoided that increase (Figure 5c). This rule preserved more decisions than discounting only the latest arrival at the matched second swap. The ordering reversed in Surrey, where fewer pairs were active and changes included additions and removals (Figure 5d).
- **Averaging and accuracy.** In exploratory single-window comparisons, averaging changed fewer decisions than a joint decoder in two of three tasks. The reductions were 3.8 and 1.6 percentage points for two talkers and 7.5 and 8.4 for motor imagery across the two analyses. Motor imagery accuracy was about two points lower in the primary analysis. The four-talker comparison was inconclusive.
- **Recovery and smoothing.** With overlapping windows, most switches came from new EEG. In exploratory replays with a fixed target, exponential smoothing with a time constant of one quarter of a window cut these switches by 78% for two talkers and 59% for motor imagery. Waiting for the two layouts to agree before restoring a pair saved about 0.2 switches per night without smoothing. After smoothing, the largest estimated additional saving was 0.032 per night. The delay in following a new target remains untested.

All analyses were offline. The five task datasets contributed 92 participant records. Participant overlap between the two four-talker datasets is unknown. The contact histories came from separate sleep studies covering 17 and 79 nights. The prespecified replay in Table S33 combined 52 EEG records from two additional datasets with the 79-night histories. The change rate used 40 nights with eligible transitions and accuracy used 74 nights with decodable data.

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

Each test's protocol, program and criteria were fixed before its mean effects were seen. [checksums.csv](checksums.csv) lists the original SHA-256 values and times (author's clock). The protocols are available from the author. The verification scripts, slope inputs and listener summary were added after the seven tests. Section S16.2 records the software versions used for the analyses.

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
