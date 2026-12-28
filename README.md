# EEG decision stability

**An EEG decoder can overturn a correct decision when an electrode fails or recovers, even on the same stretch of signal. Which simple rules help, and when are they not needed?**

[Check the results](#check-the-results) · [The two theorems](#what-the-two-theorems-say) · [Program guide](programs/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/overview-dark.svg">
  <img src="figures/overview.svg" width="880" alt="The same EEG window is decoded twice. With the first set of electrodes the decoder chooses talker A, which is correct. After two of the eight electrode pairs fail and two spare pairs take over, it chooses talker C, which is wrong.">
</picture>

<sub>Illustration with example scores. Each mark is a left–right pair of contacts.</sub>

The decision can be which talker a person listens to, or which movement a person imagines. Even with the averaging described below, replacing two pairs changed 16% to 24% of the decisions in three public datasets.

This repository accompanies the manuscript *Stability of EEG Decoder Decisions When Electrodes Fail and Recover* by [Yiming Shen](https://orcid.org/0009-0004-6282-3755), University of Massachusetts Boston.

## The idea

In the example above, eight working pairs give 70 subsets of four pairs each. Each subset's decoder scores every talker. The device selects the talker with the highest weighted average. When two pairs are replaced, 15 subsets keep exactly the same scores. How much weight should each subset carry?

## What the two theorems say

Both theorems compare fixed linear rules for combining subset scores. They assume that a given subset produces the same scores in every layout that contains it. The weights can vary by layout, but they sum to one and stay fixed across candidates and time windows.

**Theorem 1 · Scores.** If the subset scores have finite means, equal weights minimize both the worst and the average expected loss from a change in scores. This holds for any convex loss, over all swaps and all ways of numbering the pairs.

**Theorem 2 · Decisions.** Even a small score change can put a different talker first. Under the paper's Gaussian model, equal weights minimize the largest probability of a change in the winner across all swaps. The model treats positions as interchangeable and gives candidates independent noise of equal variance. The result holds for any number of candidates, whichever one leads.

**Which swaps become riskier?** Proposition 1 predicts that small departures from equal weighting shift risk toward swaps involving the pairs given more weight. For each of the two datasets in test 1, the model predicted that one extra percentage point of weight on the swapped pairs would raise the chance of a decision change by **0.59 percentage points**. The observed increase was **0.58**.

| Risk slope (Figure 2c) | Two talkers | Motor imagery |
|---|---:|---:|
| Predicted from equal-weight scores | **0.59** | **0.59** |
| Observed with assigned position weights | **0.58** | **0.58** |

These are group means. At the individual level, the predicted and observed slopes agreed closely only in motor imagery. [Reconstruct Figure 2c from score moments and change counts](data/slopes/README.md).

## Check the results

Both checks run offline with Python 3.8 or later and its standard library. Run them from the repository root.

```bash
python3 verify_slopes.py
python3 verify_results.py
```

**Figure 2c.** [verify_slopes.py](verify_slopes.py) computes the prediction from the mean target lead and five score covariances per participant. It computes the observed slope separately from assigned weights and counts of changed decisions. Only then does it check all 24 pairs of slopes against the figure data. Run `python3 verify_slopes.py --inputs-only` to use just the [three input tables](data/slopes/README.md).

**Worst swaps.** [verify_results.py](verify_results.py) recomputes the group means and 95% intervals from the [test 1 summaries](figures/data/learned.csv) and [52 anonymous listener summaries](data/test6_listeners.csv).

| Held-out worst swap, two pairs replaced | Difference in decision change rate | 95% CI |
|---|---:|---:|
| Test 1 · Learned minus equal weights | +0.26 pp | −0.51 to +1.03 |
| Test 6 · Random minus equal weights | **+1.59 pp** | **+0.88 to +2.30** |

The outcome is how often the decision changes, whether or not it was correct. Positive differences mean fewer changes with equal weights. In test 6, **39 of 52 listeners** had fewer changes (12 of 16 with four talkers and 27 of 36 with two). The two datasets carry equal weight. Test 1 used two other datasets and found no statistically significant difference between learned and equal weights on this measure.

[How to read the data, reproduce the intervals and compare Tables II and S33](data/README.md)

## What the article shows

- **Averaging and accuracy.** In exploratory single-window comparisons, averaging changed fewer decisions than a joint decoder in two of three tasks. The reductions were 3.8 and 1.6 percentage points for two talkers and 7.5 and 8.4 for motor imagery across the two analyses. Motor imagery accuracy was about two points lower in the primary analysis. The four-talker comparison was inconclusive.
- **Recovery and smoothing.** With overlapping windows, most switches came from new EEG. In exploratory replays with a fixed target, exponential smoothing with a time constant of one quarter of a window cut these switches by 78% for two talkers and 59% for motor imagery. Waiting for the two layouts to agree before restoring a pair saved about 0.2 switches per night without smoothing. After smoothing, the largest estimated additional saving was 0.032 per night. The delay in following a new target remains untested.

All analyses were offline. The five task datasets contributed 92 participant records. The failure traces came from other people over two series of 17 and 79 nights.

## The seven tests

| Test | Question | Section |
|:-:|---|:-:|
| 1 | [Do learned weights protect the worst swap?](programs/weighting/learned-weights/run.py) | V‑B |
| 2 | [How should a decoder weight spare pairs?](programs/weighting/reliability-and-spares/run.py) | V‑C |
| 3 | [What happens when we replay failures from 17 nights?](programs/validation/ceegrid-17-nights/replay.py) | V‑C |
| 4 | [When should a recovered pair return?](programs/recovery/delayed-return/waiting.py) | V‑D |
| 5 | [Do the rules hold over 79 nights at home?](programs/validation/eesm19-79-nights/home.py) | V‑C, V‑D |
| 6 | [Do the findings hold in two additional datasets?](programs/validation/52-listeners/listeners.py) | V‑A, V‑D |
| 7 | [Does waiting for agreement help when windows overlap?](programs/recovery/overlapping-windows/overlap.py) | V‑D |

[All programs by research question](programs/README.md) · [Table S36 output labels](programs/recovery/overlapping-windows/README.md)

Each test's protocol, program and criteria were fixed before its mean effects were seen. [checksums.csv](checksums.csv) lists the original SHA-256 values and times (author's clock). The protocols are available from the author. The verification scripts, slope inputs and listener summary were added after submission.

## Run it

To redraw the ten figures from [figure data](figures/data), use Python 3 and LaTeX with TikZ and newtx.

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
