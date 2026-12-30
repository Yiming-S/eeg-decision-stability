# EEG analysis programs

To check the reported numbers, start with the [participant summaries](../data/README.md) and run `python3 verify_results.py` from the repository root. To work with the original scripts, [restore the original folders](#restore-the-original-folders) first.

## Find an analysis

| Topic | Question | Programs |
|---|---|---|
| [Decision model](decision-model/) | How often does a score change alter the decision? | [Motor imagery](decision-model/bci-iv-2a/run.py) · [Two talkers](decision-model/ear-saad/run.py) · [Probability calculation](decision-model/ear-saad/core.py) |
| | How does the predicted worst swap depend on score correlation? | [Shared correlation](decision-model/shared-correlation/worst_swap.py) · [Correlation for each swap](decision-model/swap-specific-correlation/own_correlation.py) |
| [Decoder comparisons](decoder-comparisons/) | How does subset averaging compare with a tuned joint decoder? | [Four talkers](decoder-comparisons/nemar/run.py) · [Two talkers](decoder-comparisons/ear-saad/run.py) · [Motor imagery](decoder-comparisons/bci-iv-2a/run.py) |
| | What changes when only one pair is replaced? | [Single-pair swaps](decoder-comparisons/single-pair-swap/one_pair.py) |
| [Weighting](weighting/) | Can training data, failure rates or spare locations guide weighting? | [Learned weights](weighting/learned-weights/run.py) · [Reliability and spares](weighting/reliability-and-spares/run.py) |
| [Recovery](recovery/) | When should a recovered pair rejoin the decoder? | [Delayed return](recovery/delayed-return/waiting.py) · [Agreed return](recovery/agreed-return/agree.py) · [Overlapping windows](recovery/overlapping-windows/overlap.py) |
| [Validation](validation/) | How do the rules perform under recorded electrode failures? | [Extract failures](validation/ceegrid-17-nights/nights.py) · [Replay 17 nights](validation/ceegrid-17-nights/replay.py) · [Replay 79 nights](validation/eesm19-79-nights/home.py) |
| | Do the findings hold in two additional listening datasets? | [52 listeners](validation/52-listeners/listeners.py) · [Listener summaries](../data/test6_listeners.csv) |
| [Sensitivity](sensitivity/) | How do decoder design, data splits and model assumptions affect the results? | [Held output](sensitivity/decoder-and-model-checks/smoothing.py) · [Missing pairs](sensitivity/decoder-and-model-checks/dropout.py) · [Whole recordings](sensitivity/decoder-and-model-checks/halves.py) · [Model assumptions](sensitivity/decoder-and-model-checks/sensitivity.py) · [Shared routines](sensitivity/decoder-and-model-checks/shared.py) |
| | What changes with exponential smoothing or weights based on noise? | [Score smoothing](sensitivity/smoothing-and-weighting/score_smoothing.py) · [Noise weighting and tuning](sensitivity/smoothing-and-weighting/noise_weights.py) · [Shared routines](sensitivity/smoothing-and-weighting/shared.py) |

## The seven prespecified tests

| Test | Analysis | Supplement |
|---:|---|---|
| 1 | [Learned weights and the worst swap](weighting/learned-weights/run.py) | S5.3 |
| 2 | [Reliability and spare pairs](weighting/reliability-and-spares/run.py) | S5.4 |
| 3 | [Failures recorded over 17 nights](validation/ceegrid-17-nights/replay.py) | S14.1 |
| 4 | [Delayed return](recovery/delayed-return/waiting.py) | S14.2 |
| 5 | [Failures recorded over 79 nights at home](validation/eesm19-79-nights/home.py) | S14.3 |
| 6 | [Two additional listener datasets](validation/52-listeners/listeners.py) | S14.4 |
| 7 | [Overlapping windows](recovery/overlapping-windows/overlap.py) · [Output labels for Tables S35 and S36](recovery/overlapping-windows/README.md) | S14.6 |

For the [Surrey replay](validation/ceegrid-17-nights/replay.py), `lighter` defines the discount rules. The `late` mask tracks active pairs that have not remained in use continuously since the start. The `newcomers` mask resets at every layout change, including a removal without an addition. See the [manuscript guide](../README.md#manuscript-guide) for the Figure 5d and Table S21 contrasts.

## Restore the original folders

Several scripts use dated folder names to find one another. Each row of [paths.csv](paths.csv) pairs the `original_folder` recorded in [checksums.csv](../checksums.csv) with its `public_folder` relative to this directory. The script names and contents are unchanged.

From the repository root, use Python 3.8 or later. The [restoration script](../restore_paths.py) uses only the standard library.

```bash
python3 restore_paths.py --check
python3 restore_paths.py ../original-programs
```

The first command checks the original manifest and the SHA-256 digests of all 26 scripts without writing files. The second repeats those checks, copies the scripts and the Table S36 note into 18 dated folders, and verifies each copy. Choose a new destination whose parent exists. The script refuses to overwrite an existing path.

## Recorded environments

The [first-swap weighting analysis](weighting/reliability-and-spares/run.py) used Python 3.13.9, NumPy 2.1.3 and SciPy 1.15.3 on macOS. The [Surrey replay](validation/ceegrid-17-nights/replay.py) used Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1 and PyTorch 2.11.0+cu128 on a GeForce RTX 5070 Ti. These versions document the original runs. The three standalone verification commands in the main README use only the Python standard library.

## Inputs for the original analyses

Run each analysis from its restored folder. For scripts that read `EXPERIMENTS`, set it to the absolute path of the directory containing all 18 folders. Some scripts also look for inputs relative to their own location.

- The [Ear-SAAD analysis](decision-model/ear-saad/run.py) reads `tables/splits.csv` and saved scores from a separate sibling directory named `2026-12-12-earsaad-nested-extensions`.
- [Test 6](validation/52-listeners/listeners.py) uses a local `lock.json`, prepared speech envelopes and overnight contact states.

Supply these inputs and the [public recordings](../README.md#run-it) separately. The 19 protocols listed in the manifest are available from the author. The restoration script copies only the public programs and the note.
