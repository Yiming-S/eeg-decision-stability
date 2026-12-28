# EEG decision stability

**An EEG decoder can overturn a correct decision when an electrode fails or recovers, even on the same stretch of signal. Which simple rules help, and when are they not needed?**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/overview-dark.svg">
  <img src="figures/overview.svg" width="880" alt="The same EEG window is decoded twice. With the first set of electrodes the decoder chooses talker A, which is correct. After two of the eight electrode pairs fail and two spare pairs take over, it chooses talker C, which is wrong.">
</picture>

<sub>Illustration with example scores. Each mark is a left–right pair of contacts.</sub>

The decision can be which talker a person listens to, or which movement a person imagines. Even with the averaging described below, replacing two pairs changed 16% to 24% of the decisions in three public datasets.

This repository holds the main programs and the figure data of the article *Stability of EEG Decoder Decisions When Electrodes Fail and Recover* by [Yiming Shen](https://orcid.org/0009-0004-6282-3755), University of Massachusetts Boston (not published yet).

## The idea

A layout of electrodes contains many small subsets. Each subset has its own decoder, and the device takes a weighted average of their scores. When an electrode fails, every subset without it keeps its score, so part of the evidence stays in place. Two questions remain: how should the subsets be weighted, and when should an electrode that works again return?

## What the article shows

- **Equal weights guard against the worst case if no electrode is known to be better.** This is proved for fixed weights under a Gaussian model in which all electrode positions are alike and the noise is independent and equal across the choices. In 52 listeners, equal weights changed 1.59 percentage points fewer decisions than random weights in the worst replacement of two pairs (held-out EEG, 95% CI 0.88 to 2.30). Against learned weights, in two other datasets, the test was inconclusive.
- **Averaging was steadier than one decoder for the whole layout in two of three tasks.** In exploratory analyses of single windows, two per task, it changed 3.8 and 1.6 points fewer decisions for two talkers and 7.5 and 8.4 in motor imagery, where accuracy seemed about 2 points lower. For four talkers the result was inconclusive.
- **With overlapping windows, almost all output switches come from new EEG.** Per night, new EEG caused over 1,000 and layout changes less than one. Smoothing the scores with a time constant of a quarter window removed 78% (two talkers) and 59% (motor imagery) of the switches from new EEG (exploratory, fixed target). Returning an electrode only when both layouts agree, instead of at once, saved about 0.2 without smoothing and little after it. How fast a smoothed decoder follows a new target is untested.

Everything was computed offline: 92 participant records from five public datasets, with electrode failures recorded in other people over 17 and 79 nights.

## The seven tests

| Test | Question | Program | Section |
|:-:|---|---|:-:|
| 1 | Are learned weights better? | [learned-weights-worst-swap](programs/2026-12-23-learned-weights-worst-swap) | V‑B |
| 2 | Do uneven weights pay if something is known about the contacts? | [reliability-weights](programs/2026-12-23-reliability-weights) | V‑C |
| 3 | What happens under recorded failures (17 nights)? | [real-nights](programs/2026-12-23-real-nights) | V‑C |
| 4 | When should a recovered pair return? | [when-to-change](programs/2026-12-23-when-to-change) | V‑D |
| 5 | Do the rules hold in other nights (79 nights)? | [home-nights](programs/2026-12-23-home-nights) | V‑C,&nbsp;V‑D |
| 6 | Do the rules hold in two additional datasets? | [new-listeners](programs/2026-12-23-new-listeners) | V‑A,&nbsp;V‑D |
| 7 | Does a return on agreement help if windows overlap? | [overlapping-windows](programs/2026-12-24-overlapping-windows) | V‑D |

Each test's protocol, program and criteria were fixed before its mean effects were seen. [checksums.csv](checksums.csv) lists the SHA-256 values and times (author's clock). The protocols are available from the author.

<details>
<summary><b>Model checks and further analyses</b></summary>

| Question | Program | Section |
|---|---|:-:|
| How often do choices change, given the size of the score change? | [bci2a-decision-stability](programs/2026-12-22-bci2a-decision-stability), [earsaad-formula-test](programs/2026-12-22-earsaad-formula-test) | S8, S9.5 |
| Is averaging steadier than a tuned joint decoder? | [nemar-joint-tuning](programs/2026-12-22-nemar-joint-tuning), [bci2a-joint-tuning](programs/2026-12-22-bci2a-joint-tuning), [earsaad-joint-tuning](programs/2026-12-22-earsaad-joint-tuning) | V‑F, S9 |
| What does the model give for the worst swap? | [worst-swap-model](programs/2026-12-25-worst-swap-model), [worst-swap-own-correlation](programs/2026-12-25-worst-swap-own-correlation) | S10.7 |
| What does a return on agreement save in single windows? | [return-when-agreed](programs/2026-12-24-return-when-agreed) | V‑D, S10.14 |
| What changes with a held output, one decoder for all layouts, unsplit recordings or unequal noise? | [smoothing-dropout-sensitivity](programs/2026-12-24-smoothing-dropout-sensitivity) | S11.1–S11.4 |
| What changes with smoothed scores, weights that follow the noise, or both methods tuned? | [score-smoothing-noise-weights](programs/2026-12-25-score-smoothing-noise-weights) | S11.5–S11.7 |
| What if only one pair is replaced? | [one-pair-replaced](programs/2026-12-25-one-pair-replaced) | S11.7 |

</details>

## Run it

This redraws the ten figures from `figures/data` (Python 3 and LaTeX with TikZ and newtx):

```bash
python3 figures/draw.py
```

The analysis programs also need the public recordings and stored files from earlier runs. Neither is included, and the paths have to be adapted.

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
