"""Observable moment bound with a noisy marker. Run after reconstruct.py.
No resampling of individual yeast cells. Variance is a plug-in population moment.
"""

from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
all_pairs = pd.read_csv(base / "gal10_pairs.csv")
kept = all_pairs.query("contain>=.90 and peak_ok==1")
primary = kept.query("all_spots>0")
rng = np.random.default_rng(732061)
# Use exactly the primary resamples in analyze.py when all fields are retained.
main_weights = {}
for rep, n in primary.groupby("dataset").field.nunique().items():
    main_weights[rep] = rng.multinomial(n, np.ones(n) / n, size=10000)
secondary = np.random.default_rng(84137)


def totals(f, m=5, tau=3, measure="cyto"):
    y = f[measure].to_numpy(dtype=float)
    z = f.peak.to_numpy() >= tau
    h = y >= m
    vals = np.column_stack([np.ones(len(f)), y, y**2, z, h, z & h, ~z & (y == m), y * ~z])
    return pd.DataFrame(vals).groupby(f.field.to_numpy()).sum().to_numpy()


def evaluate(x, m=5):
    n, a, b, z, h, hz, edge, silent_y = x.T
    mu = a / n
    var = b / n - mu**2
    u = (2 * var - mu) / (4 * mu**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        effect = hz / h - z / n
        limit = u * m * edge / h
        cov = (a - silent_y) / n - mu * z / n
        climit = u * silent_y / n
        return dict(
            mean=mu,
            variance=var,
            Fano=var / mu,
            u=u,
            n_high=h,
            boundary_negative=edge,
            enrichment=effect,
            upper=limit,
            gap=effect - limit,
            cov=cov,
            cov_upper=climit,
            cov_gap=cov - climit,
        )


def make_row(t, rep, label, m=5, tau=3, measure="cyto", resample=False):
    x = totals(t, m, tau, measure)
    result = dict(dataset=rep, sample=label, m=m, tau=tau, **evaluate(x.sum(axis=0), m))
    if resample:
        weights = main_weights[rep]
        if weights.shape[1] != len(x):
            weights = secondary.multinomial(len(x), np.ones(len(x)) / len(x), size=10000)
        stat = evaluate(weights @ x, m)
        for key in ("enrichment", "gap", "cov_gap"):
            result[key + "_lo"], result[key + "_hi"] = np.nanquantile(stat[key], [0.025, 0.975])
        result["finite_resamples"] = int(np.isfinite(stat["enrichment"]).sum())
    return result


out = []
fields = []
for r, t in primary.groupby("dataset"):
    vals = totals(t)
    ag = pd.DataFrame(
        vals.astype(int),
        columns=["n", "sum_y", "sum_y2", "positive", "high", "high_pos", "edge_neg", "sum_y_neg"],
    )
    ag.insert(0, "field_order", np.arange(1, len(ag) + 1))
    ag.insert(0, "dataset", r)
    fields.append(ag)
    out.append(make_row(t, r, "primary", resample=True))
    out.append(make_row(kept[kept.dataset == r], r, "incl. empty", resample=True))
    out.append(make_row(t[t.contain == 1], r, "100% overlap", resample=True))
    out.append(make_row(t, r, "fitted cyto", measure="cyto_fit", resample=True))
    out.append(make_row(t[t.nuclear > 0], r, "require nuclear spot", resample=True))
    for tau in [2, 3, 4, 6, 10, 15, 20]:
        for m in range(1, 11):
            if tau == 3 and m == 5:
                continue
            out.append(
                make_row(
                    t, r, "primary", m=m, tau=tau, resample=(m == 5 or (tau == 3 and m == 10))
                )
            )
pd.concat(fields, ignore_index=True).to_csv(base / "field_totals.csv", index=False)
df = pd.DataFrame(out)
df.to_csv(base / "bounds.csv", index=False, float_format="%.11g")
core = df.query("sample=='primary' and m==5 and tau==3")
print(core.to_string(index=False))
print("Matched-rate enrichment gaps for m=5 by intensity cutoff, percentage points")
print(
    df.query("sample=='primary' and m==5").pivot(index="tau", columns="dataset", values="gap")
    * 100
)
print("Matched-rate enrichment gaps for m=5 by QC rule, percentage points")
print(df.query("m==5 and tau==3").pivot(index="sample", columns="dataset", values="gap") * 100)
print(df.query("sample=='primary' and m==10 and tau==3 and dataset==3").to_string(index=False))
