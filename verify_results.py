"""Check selected contrasts in Tables II and S33 and the mean slopes in Figure 2c."""

import csv
import math
from pathlib import Path
from statistics import mean, variance
import sys


ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def critical_t(df):
    """Find the 97.5th Student t percentile without a statistics package."""
    # Integrate the density from 0 to x by Simpson's rule and solve for area .475.
    # Both comparisons have at least 8 degrees of freedom, so t < 3.
    check(df >= 8, "Unexpected degrees of freedom")
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def density(t):
        return norm * (1 + t * t / df) ** (-(df + 1) / 2)

    low, high = 0.0, 3.0
    for _ in range(40):
        x = (low + high) / 2
        h = x / 256
        area = h / 3 * (density(0) + density(x) + math.fsum(
            (4 if i % 2 else 2) * density(i * h) for i in range(1, 256)
        ))
        if area < 0.475:
            low = x
        else:
            high = x
    return (low + high) / 2


def paired_interval(groups):
    """Average the two dataset means equally, with a Welch–Satterthwaite interval."""
    # Each group contains one paired difference per person, in percentage points.
    estimate = mean(mean(g) for g in groups)
    terms = [variance(g) / (4 * len(g)) for g in groups]
    total = sum(terms)
    check(math.isfinite(total) and total > 0, "Invalid variance of the paired differences")
    df = total**2 / sum(v**2 / (len(g) - 1) for v, g in zip(terms, groups))
    half_width = critical_t(df) * math.sqrt(total)
    return estimate, estimate - half_width, estimate + half_width


def compare(label, groups, reported):
    result = paired_interval(groups)
    estimate, low, high = result
    print(f"{label}: {estimate:+.2f} pp (95% CI {low:.2f} to {high:.2f})")
    check(tuple(round(x, 2) for x in result) == reported,
          f"{label} differs from the reported values {reported}")


def test_one():
    rows = read_table("figures/data/learned.csv")
    groups = []
    print("Test 1 | How does weighting affect the worst swap?")
    for task, version, n in [("two-talker", "own", 15), ("motor imagery", "all", 9)]:
        cohort = [r for r in rows if (r["dataset"], r["version"]) == (task, version)]
        check(len(cohort) == n and {int(r["person"]) for r in cohort} == set(range(1, n + 1)),
              f"Expected {n} distinct participants for {task}")
        predicted = mean(float(r["slope_expected"]) for r in cohort)
        observed = mean(float(r["slope_arbitrary"]) for r in cohort)
        print(f"  {task} (n={n}): predicted slope {predicted:.2f}, observed {observed:.2f}")
        check((round(predicted, 2), round(observed, 2)) == (0.59, 0.58),
              f"Unexpected risk slopes for {task}")
        groups.append([float(r["changed_worst_learned"]) - float(r["changed_worst_equal"])
                       for r in cohort])
    compare("  Learned minus equal", groups, (0.26, -0.51, 1.03))


def test_six():
    rows = read_table("data/test6_listeners.csv")
    check(len(rows) == 52, "Expected 52 listener summaries")
    groups = []
    print("Test 6 | How often did choices change on held-out windows?")
    for task, prefix, n, wins, effect in [("four-talker", "F", 16, 12, 1.54),
                                         ("two-talker", "T", 36, 27, 1.64)]:
        cohort = [r for r in rows if r["task"] == task]
        expected = {f"{prefix}{i:02d}" for i in range(1, n + 1)}
        check(len(cohort) == n and {r["row_id"] for r in cohort} == expected,
              f"Expected {n} distinct listener rows for {task}")
        differences = []
        for row in cohort:
            equal, random = float(row["equal_pct"]), float(row["random_pct"])
            check(0 <= equal <= 100 and 0 <= random <= 100, "Invalid percentage")
            difference = random - equal
            check(abs(difference - float(row["random_minus_equal_pp"])) < 1e-10,
                  f"Inconsistent difference in row {row['row_id']}")
            differences.append(difference)
        count = sum(x > 0 for x in differences)
        print(f"  {task}: {mean(differences):+.2f} pp, {count}/{n} favored equal weights")
        check((round(mean(differences), 2), count) == (effect, wins),
              f"Unexpected paired result for {task}")
        groups.append(differences)
    compare("  Random minus equal", groups, (1.59, 0.88, 2.30))
    compare("  Equal minus random (Table S33)", [[-x for x in g] for g in groups],
            (-1.59, -2.30, -0.88))
    print(f"  Fewer changes with equal weights: {sum(x > 0 for g in groups for x in g)}/52")


if __name__ == "__main__":
    try:
        test_one()
        test_six()
    except (OSError, csv.Error, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        sys.exit(f"Verification failed: {exc}")
    print("All reported values checked above agree at the precision shown in the paper.")
