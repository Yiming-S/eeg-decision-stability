**Reading Table S36 (overlapping windows)**

In the two comparisons below, [overlap.py](overlap.py) downweights pairs that joined at the most recent layout change. It halves a subset's weight once for each new pair it contains, then normalizes the subset weights to sum to one within each layout.

| Original output label | Table S36 row | Equal-weight reference |
|---|---|---|
| `new arrivals half` | New arrivals half, immediate return | All eligible pairs return immediately |
| `spares half` | New arrivals half, five in use | At most five pairs in use |

The overlapping-window replay did not test persistent half weight for pairs outside the initial layout. The primary comparison in test 7 (Table S35) used equal weights for both agreed and immediate return.
