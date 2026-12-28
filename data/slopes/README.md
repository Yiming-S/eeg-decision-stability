# Figure 2c · How much does extra weight change the risk of a decision switch?

One additional percentage point of weight on the replaced pairs corresponds to about 0.59 percentage points more switches in the model and 0.58 in the recorded decisions. A switch counts even when both decisions are wrong.

| Test 1 data | People | Predicted slope | Observed slope |
|---|---:|---:|---:|
| Ear-SAAD, two talkers (`own`) | 15 | 0.594365 | 0.581070 |
| BCI Competition IV 2a, motor imagery (`all`, day 2) | 9 | 0.590155 | 0.579789 |

## Run the calculation

From the repository root with Python 3.8 or later, run

```bash
python3 verify_slopes.py --inputs-only
python3 verify_slopes.py --individual
```

The first command needs only [verify_slopes.py](../../verify_slopes.py) and the three CSV files below. It uses the Python standard library. The second prints individual results and checks the 24 pairs of slopes against [the figure table](../../figures/data/learned.csv) within an absolute tolerance of $10^{-8}$. The default command performs the same check without printing individual rows.

Both calculations start from the same archived subset scores. The prediction uses score moments alone. The observation uses counts of switches under assigned weights and equal weights. Neither calculation reads a saved slope. This check begins after EEG decoding and does not repeat training or establish accuracy in a new population.

## Inputs

| Task | Windows per person $T$ | Candidates $J$ | Available positions $N$ | Active $m$ | Subsets per layout | Unordered swaps | Signed directions |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ear` | 60 | 2 | 9 | 7 | 35 | 378 | 48 |
| `mi` | 288 | 4 | 10 | 8 | 70 | 630 | 54 |

Each position is an electrode pair. Each subset has $k=4$ positions. A swap replaces $d=2$ active positions with the two spare positions.

- [score_moments.csv](score_moments.csv) has one row per participant. `lead` is the average target score minus the mean rival score over windows and subsets. `q0` through `q4` are residual score covariances grouped by the number of shared positions.
- [position_weights.csv](position_weights.csv) gives the assigned position coefficients `b1` through `b10`. The same coefficients apply to everyone in a task. Three orthogonal bases of the zero-sum space each contribute both signs of every direction. The original program scaled each direction to a target root mean square departure of 0.21 from equal subset weights, subject to a maximum absolute departure of 0.35, in units of the equal weight.
- [change_counts.csv](change_counts.csv) has one row per participant and direction, including `0` for equal weights. `changes` counts switches over all windows and unordered swaps. `c1` through `c10` each count switches involving that position as an outgoing or incoming pair. Each switch contributes to four counts, so their sum is four times `changes`. The tenth position is blank for `ear` in both tables.

`row_id` labels the rows in ascending order of `lead` within each task. The tables omit source identifiers, timestamps, window labels and individual decisions. A pair of reconstructed slopes can still be matched numerically to a row in the published figure table.

## Prediction from the score moments

For each window $t$ and subset $S$, center the $J$ candidate scores by subtracting their mean. Subtract a further $\ell(\mathbf{1}_{j=y_t}-1/J)$ from candidate $j$, where $\ell$ is `lead` and $y_t$ is the target. Denote the residual by $R_{tSj}$. For each overlap $h$, average the following quantity over all subset pairs with $|S\cap U|=h$, including self-pairs for $h=4$.

$$
q_h=\operatorname{mean}_{|S\cap U|=h}
\frac{\sum_{t,j}R_{tSj}R_{tUj}}{T(J-1)}.
$$

Under the model, all swaps have the same overlap structure. Take two representative layouts $L$ and $M$ and write $D=L\triangle M$ for the four changed positions. Average $q_{|S\cap U|}$ over all four-position subsets $S,U$ of $L$ to obtain the variance $V$. Taking $S$ from $L$ and $U$ from $M$ instead gives the cross-covariance. Divide it by $V$ to obtain $\rho$.

To differentiate at equal weights, increase the coefficients of all positions in $D$ together. The relative change in subset weight per unit step is $g(S)=|S\cap D|-kd/m$. Each marginal variance has zero first derivative because the within-layout covariance matrix has constant row sums and the perturbations sum to zero. The derivative of the cross-covariance and the derivative of the share on replaced positions are

$$
C'=\operatorname{mean}_{S\subset L,\,U\subset M} q_{|S\cap U|}\,[g(S)+g(U)],
\qquad x'=d(1-d/m)\frac{m-k}{m(m-1)}.
$$

The predicted slope is $C'/(Vx')$ times the derivative of the Gaussian switch probability with respect to $\rho$, holding $\ell/\sqrt V$ fixed. The verifier constructs the covariance averages directly. It uses 40-point Gauss–Hermite integration per normal variable and the original central difference step of $10^{-4}$. For the bivariate normal probability it integrates over correlation with 64-point Gauss–Legendre quadrature. The [original analysis](../../programs/weighting/learned-weights/run.py) used an overlap expansion and Owen's T function.

## Observation from the change counts

For assigned coefficients $b$, subset $S$ in layout $L$ receives weight

$$
w(S,L)=\frac{1+\sum_{j\in S}b_j-(k/m)\sum_{j\in L}b_j}{\binom{m}{k}}.
$$

Each subset divides its weight equally among its $k$ positions. Averaging the outgoing and incoming shares and subtracting the equal-weight share $d/m$ gives the extra share $x_D$. Because $\sum_j b_j=0$ and the two layouts together cover all $N$ positions,

$$
x_D=\gamma\sum_{j\in D} b_j,\qquad
\gamma=\frac{N(m-k)}{2m^2(m-1)}.
$$

Write $c_j(b)$ for the count in position $j$. Each set of four changed positions admits three unordered splits into outgoing and incoming pairs. The slope through the origin for this direction is therefore

$$
\hat\beta_b=
\frac{\gamma\sum_j b_j[c_j(b)-c_j(0)]}
{3T\sum_{D:\,|D|=4} x_D^2}.
$$

The numerator follows by summing the extra share over switches and subtracting the same sum under equal weights. This is why position counts suffice. Average the separate slopes equally over signed directions, then average participants within each task. The archive comparison uses `slope_arbitrary` and `slope_expected`. The `slope_learned` column answers a different question.

## Provenance

The three tables were extracted after submission from the original test 1 records. The score archives used for extraction match the SHA-256 values in [the frozen program](../../programs/weighting/learned-weights/run.py). The [original manifest](../../checksums.csv) covers the original analysis. The [separate checksums](SHA256SUMS) cover only these three CSV files.
