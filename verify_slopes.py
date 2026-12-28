"""Reconstruct Figure 2c from score moments and integer change counts (Python 3.8+)."""

import argparse
import csv
from functools import lru_cache
from itertools import combinations
from math import asin, comb, erfc, exp, fsum, isfinite, pi, sin, sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
# Participant count, windows, available pair positions, candidates, archive columns.
TASKS = {"ear": (15, 60, 9, 2, "two-talker", "own"),
         "mi": (9, 288, 10, 4, "motor imagery", "all")}
K = 4  # positions in each subset
D = 2  # positions replaced at each end
STEP = 1e-4


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(None)
def quadrature(order, normal):
    """Nodes and probability weights for N(0,1) or uniform [-1,1]."""
    # Orthonormal Hermite / Legendre recurrence. Consecutive degrees have
    # interlacing roots. Each interval therefore brackets one simple zero.
    b = [0.] + [sqrt(i) if normal else i / sqrt(4*i*i - 1) for i in range(1, order+1)]

    def polynomial(x, degree):
        last, curr, norm = 0., 1., 0.
        for i in range(degree):
            norm += curr*curr
            last, curr = curr, (x*curr - b[i]*last) / b[i+1]
        return curr, norm

    bound = 2*sqrt(order) if normal else 1.
    roots = []
    for degree in range(1, order+1):
        ends = [-bound] + roots + [bound]
        roots = []
        for lo, hi in zip(ends, ends[1:]):
            sign = polynomial(lo, degree)[0] < 0
            for _ in range(60):
                mid = (lo + hi) / 2
                if mid == lo or mid == hi:
                    break
                if (polynomial(mid, degree)[0] < 0) == sign:
                    lo = mid
                else:
                    hi = mid
            roots.append((lo + hi) / 2)
    rule = [(x, 1 / polynomial(x, order)[1]) for x in roots]
    require(abs(fsum(w for _, w in rule)-1) < 1e-12, "Quadrature normalization")
    return rule


def change_probability(classes, a, r):
    """Probability that two correlated Gaussian score vectors disagree."""
    # Integrate the bivariate normal density in correlation (Plackett's
    # identity). Substitution rho = sin(theta) removes the square root.
    angle = asin(r)
    terms = []
    for x, w in quadrature(64, False):
        s = sin(angle * (x+1) / 2)
        terms.append((w * angle / (2*pi), -0.25/(1-s), -0.25/(1+s)))

    def both(h, q):
        d2, s2 = (h-q)**2, (h+q)**2
        base = erfc(-h/sqrt(2)) * erfc(-q/sqrt(2)) / 4
        return base + fsum(w * exp(u*d2 + v*s2) for w, u, v in terms)

    def agreement(x, z):
        y = r*x + sqrt(1-r*r)*z
        target = both(x+a, y+a)**(classes-1)
        rival = both(x-a, y-a)
        if classes > 2:
            rival *= both(x, y)**(classes-2)
        return target + (classes-1)*rival

    nodes = quadrature(40, True)
    return 1 - fsum(wx*wz*agreement(x, z) for x, wx in nodes for z, wz in nodes)


def predicted(positions, classes, lead, q):
    """Rebuild one representative swap directly from the overlap covariances."""
    m = positions - D
    left, right = set(range(m)), set(range(D, positions))
    moved = left ^ right
    A = list(map(set, combinations(sorted(left), K)))
    B = list(map(set, combinations(sorted(right), K)))
    variance = mean(q[len(s & t)] for s in A for t in A)
    require(variance > 0, "Nonpositive variance")
    rho = mean(q[len(s & t)] for s in A for t in B) / variance
    require(abs(rho)+STEP < 1, "Correlation outside the central difference domain")

    # Give all replaced positions a unit perturbation. At equal weights
    # each marginal variance has zero derivative by exchangeability.
    def perturb(s):
        return len(s & moved) - K*D/m

    cov_derivative = mean(q[len(s & t)] * (perturb(s)+perturb(t)) for s in A for t in B)
    share_derivative = D * (1-D/m) * (m-K) / (m*(m-1))
    fall = -cov_derivative / (variance * share_derivative)
    a = lead / sqrt(variance)
    lower = change_probability(classes, a, rho-STEP)
    upper = change_probability(classes, a, rho+STEP)
    return fall * (lower-upper) / (2*STEP)


def observed(positions, windows, directions, counts):
    """Fit through the origin for each signed direction, then average."""
    m = positions - D
    gamma = positions * (m-K) / (2*m*m*(m-1))
    # Each set of four changed positions has three unordered partitions.
    moved = list(combinations(range(positions), 2*D))
    multiplicity = comb(2*D, D) // 2
    slopes = []
    for index, b in directions.items():
        delta = [v-u for u, v in zip(counts[0], counts[index])]
        numerator = gamma * fsum(v*c for v, c in zip(b, delta))
        denominator = windows * multiplicity * fsum(
            (gamma * fsum(b[j] for j in group))**2 for group in moved)
        slopes.append(numerator / denominator)
    return mean(slopes)


def table(name):
    with (ROOT / "data" / "slopes" / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            require(row["task"] in TASKS and None not in row and None not in row.values(),
                    "Invalid row in " + name)
            if row["task"] == "ear":
                require(not row.get("b10") and not row.get("c10"), "Unexpected tenth position")
            yield row


def load_inputs():
    moments, weights, counts = {}, {task: {} for task in TASKS}, {}
    for row in table("score_moments.csv"):
        task = row["task"]
        key = task, row["row_id"]
        values = [float(row[field]) for field in ("lead", "q0", "q1", "q2", "q3", "q4")]
        require(key not in moments and all(map(isfinite, values)), f"Invalid moments for {key}")
        require(int(row["windows"]) == TASKS[task][1], f"Window count for {key}")
        moments[key] = values[0], values[1:]
        counts[key] = {}
    for row in table("position_weights.csv"):
        task, index = row["task"], int(row["direction"])
        n = TASKS[task][2]
        b = [float(row[f"b{j+1}"]) for j in range(n)]
        require(index not in weights[task] and all(map(isfinite, b)), "Invalid direction")
        require(abs(fsum(b)) < 1e-12 and any(b), "Expected nonzero centered weights")
        weights[task][index] = b
    for row in table("change_counts.csv"):
        task, index = row["task"], int(row["direction"])
        key = task, row["row_id"]
        _, windows, n, *_ = TASKS[task]
        vectors = counts[key]
        c = [int(row[f"c{j+1}"]) for j in range(n)]
        total = int(row["changes"])
        require(index not in vectors and sum(c) == 2*D*total, f"Invalid counts for {key}")
        require(0 <= total <= 3*comb(n, 4)*windows and
                all(0 <= v <= min(total, 3*comb(n-1, 3)*windows) for v in c), "Count range")
        vectors[index] = c
    for task, (people, _, n, *_) in TASKS.items():
        keys = [key for key in moments if key[0] == task]
        expected = set(range(1, 6*(n-1)+1))
        labels = {f"{task[0].upper()}{i:02}" for i in range(1, people+1)}
        require({label for _, label in keys} == labels and set(weights[task]) == expected,
                "Incomplete task")
        require(all(set(counts[key]) == expected | {0} for key in keys), "Incomplete counts")
        for start in range(1, 6*(n-1)+1, 2*(n-1)):
            basis = [weights[task][i] for i in range(start, start+n-1)]
            for i, b in enumerate(basis):
                opposite = weights[task][start+i+n-1]
                require(all(abs(x+y) < 1e-12 for x, y in zip(b, opposite)), "Sign pair")
                for other in basis[:i]:
                    require(abs(fsum(x*y for x, y in zip(b, other))) < 1e-12, "Orthogonality")
    return moments, weights, counts


def check_archive(results):
    # Compare pairs without using the source identifiers or their row order.
    with (ROOT / "figures" / "data" / "learned.csv").open(encoding="utf-8", newline="") as f:
        archive = list(csv.DictReader(f))
    errors = []
    for task, (_, _, _, _, dataset, version) in TASKS.items():
        reference = sorted((float(r["slope_expected"]), float(r["slope_arbitrary"]))
                           for r in archive if (r["dataset"], r["version"]) == (dataset, version))
        actual = sorted(results[task])
        require(len(reference) == len(actual), f"Archive size for {task}")
        for a, b in zip(actual, reference):
            errors.extend(abs(x-y) for x, y in zip(a, b))
    require(all(e < 1e-8 for e in errors), "Mismatch with archived slope pairs")
    print(f"Verified {len(errors)//2} participant pairs. Maximum absolute error {max(errors):.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-only", action="store_true", help="Skip the archived figure table.")
    parser.add_argument("--individual", action="store_true", help="Show anonymous participant slopes.")
    args = parser.parse_args()
    moments, weights, counts = load_inputs()
    results = {task: [] for task in TASKS}
    for key, (lead, q) in sorted(moments.items()):
        task, label = key
        _, windows, n, classes, *_ = TASKS[task]
        p = predicted(n, classes, lead, q)
        o = observed(n, windows, weights[task], counts[key])
        require(isfinite(p) and isfinite(o), "Nonfinite slope")
        results[task].append((p, o))
        if args.individual:
            print(f"{label}  predicted {p:.10f}  observed {o:.10f}")
    for task, pairs in results.items():
        p, o = map(mean, zip(*pairs))
        print(f"{TASKS[task][4]} (n={len(pairs)})  predicted {p:.10f}  observed {o:.10f}")
    if not args.inputs_only:
        check_archive(results)


if __name__ == "__main__":
    main()
