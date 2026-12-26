# EEG decision stability

Programs and figure data for the article "Stability of EEG Decoder Decisions When Electrodes Fail and Recover".

Author: Yiming Shen, University of Massachusetts Boston

- `programs/`: main program of each analysis
- `figures/`: tables behind the figures and `draw.py`, which redraws them (Python 3 and pdflatex)
- `checksums.csv`: SHA-256 of each protocol and program and the time it was fixed (author's clock)

| Article | Folder in `programs/` |
|---|---|
| Model of changed choices (S8) | `2026-12-22-bci2a-decision-stability`, `2026-12-22-earsaad-formula-test` |
| Averaging against joint decoding (V-F, S9) | `2026-12-22-nemar-joint-tuning`, `2026-12-22-bci2a-joint-tuning`, `2026-12-22-earsaad-joint-tuning` |
| Test 1 (V-B) | `2026-12-23-learned-weights-worst-swap` |
| Test 2 (V-C) | `2026-12-23-reliability-weights` |
| Test 3 (V-C) | `2026-12-23-real-nights` |
| Test 4 (V-D) | `2026-12-23-when-to-change` |
| Test 5 (V-D) | `2026-12-23-home-nights` |
| Test 6 (V-A, V-D) | `2026-12-23-new-listeners` |
| Agreed return (V-D) | `2026-12-24-return-when-agreed` |
| Test 7 (V-D) | `2026-12-24-overlapping-windows` |
| Further analyses (S11) | `2026-12-24-smoothing-dropout-sensitivity`, `2026-12-25-score-smoothing-noise-weights`, `2026-12-25-one-pair-replaced` |
| Model values for the worst swap (S10.7) | `2026-12-25-worst-swap-model`, `2026-12-25-worst-swap-own-correlation` |

**Reading Table S36 (overlapping windows)**

In the two comparisons below, [overlap.py](programs/2026-12-24-overlapping-windows/overlap.py) downweights pairs that joined at the most recent layout change. It halves a subset's weight once for each new pair it contains, then normalizes the subset weights to sum to one within each layout.

| Original output label | Table S36 row | Equal-weight reference |
|---|---|---|
| `new arrivals half` | New arrivals half, immediate return | All eligible pairs return immediately |
| `spares half` | New arrivals half, five in use | At most five pairs in use |

The overlapping-window replay did not test persistent half weight for pairs outside the initial layout. The primary comparison in test 7 (Table S35) used equal weights for both agreed and immediate return.

The programs are unchanged copies. They need the public recordings cited in the article, which are not included, and their paths have to be adapted. The protocols are available from the author.

License: GPL-3.0-only
