"""Verify the primary calculations offline using only aggregate files, numpy and scipy."""

from pathlib import Path
import csv
import numpy as np
from scipy.stats import fisher_exact

base = Path(__file__).resolve().parent


def rows(name):
    with (base / name).open(newline="") as f:
        return list(csv.DictReader(f))


def estimates(x):
    n, y, yy, pos, high, hp, edge, negsum = x.T
    mean = y / n
    variance = yy / n - mean**2
    u = (2 * variance - mean) / (4 * mean**2)
    effect = (hp * n - pos * high) / (high * n)
    limit = 5 * edge * u / high
    return np.array([effect, limit, effect - limit, mean * (1 - pos / n) - (1 + u) * negsum / n])


def same(expected, observed):
    np.testing.assert_allclose(np.array(expected, float), observed, atol=1.0e-9, rtol=1.0e-9)


ys = rows("gal10_primary.csv")
bs = [
    r
    for r in rows("bounds.csv")
    if r["sample"] == "primary" and r["tau"] == "3" and r["m"] == "5"
]
assert len(bs) == 4 and len(ys) == 5
tab = np.loadtxt(base / "field_totals.csv", delimiter=",", skiprows=1)
assert len(tab) == 135
rng = np.random.default_rng(732061)
pool = []
print("Yeast percentage points. Each gap is the observed effect minus the matched upper bound.")
for j, (yr, br) in enumerate(zip(ys, bs), 1):
    mat = tab[tab[:, 0] == j, 2:]
    n = len(mat)
    assert int(yr["rep"]) == int(br["dataset"]) == j
    raw = mat.sum(axis=0)
    same([yr[k] for k in ["n", "pos", "high", "high_pos"]], raw[[0, 3, 4, 5]])
    score = estimates(raw)
    same([br[k] for k in ["enrichment", "upper", "gap", "cov_gap"]], score)
    B = rng.multinomial(n, np.ones(n) / n, size=10000) @ mat
    pool.append(B)
    intervals = np.quantile(estimates(B), [0.025, 0.975], axis=1).T
    same([yr["low95"], yr["high95"]], intervals[0])
    for k, idx in [("gap", 2), ("cov_gap", 3)]:
        same([br[k + "_lo"], br[k + "_hi"]], intervals[idx])
    print(
        "Set %d   effect %.2f   bound %.2f   gap %.2f [%.2f, %.2f]"
        % (j, *(100 * score[:3]), *(100 * intervals[2]))
    )
all_effect = estimates(tab[:, 2:].sum(axis=0))[0]
all_ci = np.quantile(estimates(sum(pool))[0], [0.025, 0.975])
same([ys[-1][k] for k in ["diff", "low95", "high95"]], [all_effect, *all_ci])
print("All sets   effect %.2f [%.2f, %.2f]" % (100 * all_effect, *(100 * all_ci)))
for r in rows("mouse_primary.csv"):
    a, b, c, d = [int(r[k]) for k in ["high_pos", "high", "low_pos", "low"]]
    assert b + d == int(r["n"]) and a + c == int(r["pos"])
    e = a / b - (a + c) / (b + d)
    p = fisher_exact([[a, b - a], [c, d - c]], alternative="two-sided").pvalue
    same([r["diff"], r["fisher_twosided"]], [e, p])
    print("Npas4   %2d min   effect %.2f pp   Fisher p = %.6g" % (int(r["minute"]), 100 * e, p))
print("Aggregate checks passed.")
