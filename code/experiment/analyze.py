"""Threshold enrichment, grouped uncertainty, a flux diagnostic and held-out count prediction.
Run after reconstruct.py. All comparisons are observational and exploratory.
"""

import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, nbinom, poisson
from scipy.optimize import minimize_scalar
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
rng = np.random.default_rng(732061)
boot = 10000


def write(x, name):
    d = pd.DataFrame(x)
    d.to_csv(base / (name + ".csv"), index=False, float_format="%.11g")
    return d


g0 = pd.read_csv(base / "gal10_pairs.csv")
g = g0.query("contain>=.90 and peak_ok==1 and all_spots>0").copy()
b = pd.read_csv(base / "npas4_cells.csv")
assert (len(g), g.field.nunique(), len(b)) == (4678, 135, 376)
assert (
    not g.duplicated(["field", "cell_id"]).any()
    and not g.duplicated(["field", "nucleus_id"]).any()
)


def row(y, z, m):
    z = np.asarray(z, dtype=bool)
    h = np.asarray(y) >= m
    a = np.sum(z & h)
    cc = np.sum(z & ~h)
    hz = h.sum()
    N = len(y)
    L = N - hz
    prop = z.mean()
    p = a / hz if hz else np.nan
    return dict(
        n=N,
        pos=z.sum(),
        high=hz,
        high_pos=a,
        low=L,
        low_pos=cc,
        all_frac=prop,
        high_frac=p,
        low_frac=cc / L if L else np.nan,
        diff=p - prop,
    )


def quant(z):
    return np.nanquantile(z, [0.025, 0.975])


def summat(y, z):
    h = y >= 5
    # Aggregates for field-resampling. Two blocks of thresholds (1,2) and (4,5).
    cols = [np.ones(len(y)), z, h, z * h]
    for lo in [1, 4]:
        t = sum((y >= m).astype(float) for m in (lo, lo + 1))
        u = sum(m * ((z == 0) & (y == m)) for m in (lo, lo + 1))
        cols.extend([t, z * t, u])
    return np.column_stack(cols).astype(float)


def metrics(mat):
    mat = mat.T
    n, p, h, pos = mat[:4]
    avg = p / n
    g1 = (mat[5] - avg * mat[4]) / n
    b1 = mat[6] / n
    g2 = (mat[8] - avg * mat[7]) / n
    b2 = mat[9] / n
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = np.where(b1 > 0, g1 / b1, np.nan)
        r2 = np.where(b2 > 0, g2 / b2, np.nan)
    return np.column_stack([pos / h - avg, r1, r2, g1 * b2 - g2 * b1])


yrows = []
crop = []
br = []
fits = []
scan = []
adjust = []
fitsum = []
for rep, t in g.groupby("dataset"):
    y = t.cyto.to_numpy()
    z = t.peak.to_numpy() >= 3
    v = summat(y, z)
    m = pd.DataFrame(v).groupby(t.field.to_numpy()).sum().to_numpy()
    B = rng.multinomial(len(m), np.ones(len(m)) / len(m), size=boot) @ m
    D = metrics(B)
    br.append(B)
    main = row(y, z, 5)
    a, c = quant(D[:, 0])
    yrows.append(dict(rep=str(rep), fields=len(m), **main, low95=a, high95=c))
    f = metrics(m.sum(axis=0, keepdims=True))[0]
    a, c = quant(D[:, 3])
    fits.append(dict(rep=rep, early=f[1], late=f[2], contrast=f[3], low95=a, high95=c))
    fitsum.append(D)
    for tau in [2, 3, 4, 6, 10, 15, 20]:
        for threshold in range(1, 11):
            scan.append(
                dict(
                    rep=rep, signal_threshold=tau, m=threshold, **row(y, t.peak >= tau, threshold)
                )
            )
    # Compute the high-cell-weighted mean of the within-stratum difference from baseline.
    tmp = t.copy()
    tmp["H"] = y >= 5
    tmp["Z"] = z
    tmp["HZ"] = tmp.H & tmp.Z
    tmp["area_bin"] = (
        tmp.groupby("field")
        .cell_area.transform(
            lambda x: np.minimum(2, np.floor(3 * x.rank(method="average", pct=True)))
        )
        .astype(int)
    )
    for keys in [["field"], ["field", "area_bin"]]:
        u = tmp.groupby(keys).agg(
            n=("H", "size"), p=("Z", "sum"), h=("H", "sum"), a=("HZ", "sum")
        )
        delta = (u.a - u.p * u.h / u.n).sum() / u.h.sum()
        adjust.append(
            dict(rep=rep, standardization="+".join(keys), strata=len(u), contrast=delta)
        )
    # Leave one whole data set out. Marginal single-state benchmark only.
    train = g[g.dataset != rep].cyto.to_numpy()
    mu = train.mean()

    def loss(log_k):
        k = np.exp(log_k)
        return -nbinom.logpmf(train, k, k / (k + mu)).mean()

    opt = minimize_scalar(loss, bounds=(-6, 14), method="bounded")
    assert opt.success
    k = np.exp(opt.x)
    prob = k / (k + mu)
    for threshold in [5, 8, 10]:
        crop.append(
            dict(
                heldout=rep,
                n=len(t),
                train_mean=mu,
                train_shape=k,
                m=threshold,
                n_high=sum(y >= threshold),
                observed=np.mean(y >= threshold),
                nb=nbinom.sf(threshold - 1, k, prob),
                poisson=poisson.sf(threshold - 1, mu),
                mean_nb_log_score=nbinom.logpmf(y, k, prob).mean(),
                mean_poisson_log_score=poisson.logpmf(y, mu).mean(),
            )
        )
D = metrics(sum(br))
a, c = quant(D[:, 0])
yrows.append(
    dict(rep="pooled", fields=g.field.nunique(), **row(g.cyto, g.peak >= 3, 5), low95=a, high95=c)
)
yr = write(yrows, "gal10_primary")
print(yr.to_string(index=False))
adj = write(adjust, "standardized")
print(adj.to_string(index=False))
C = write(crop, "predict")
print(C[["heldout", "m", "observed", "nb", "poisson"]].to_string(index=False))
for m, t in C.groupby("m"):
    print(
        "m",
        m,
        "MAE NB / Poisson",
        *[np.mean(np.abs(t[col] - t.observed)) for col in ["nb", "poisson"]]
    )
D = np.mean(fitsum, axis=0)
a, c = quant(D[:, 3])
fm = pd.DataFrame(fits)
fits.append(
    dict(
        rep="equal-weight",
        early=fm.early.mean(),
        late=fm.late.mean(),
        contrast=fm.contrast.mean(),
        low95=a,
        high95=c,
    )
)
print(write(fits, "flux").to_string(index=False))
scan = write(scan, "thresholds")
print(
    "Minimum, maximum over yeast grid m=1..8, cutoff=2..10",
    scan.query("m<=8 and signal_threshold<=10")["diff"].agg(["min", "max"]),
)
print(
    "Max min primary cutoff by m",
    scan.query("signal_threshold==3").groupby("m")["diff"].agg(["min", "max"]),
)
sens = []
for group, frame, meas, signal in [
    ("primary", g, "cyto", "peak"),
    ("100% overlap", g.query("contain==1"), "cyto", "peak"),
    ("incl. empty", g0.query("contain>=.90 and peak_ok==1"), "cyto", "peak"),
    ("any nuclear spot", g.query("nuclear>0"), "cyto", "peak"),
    ("fitted cyto", g, "cyto_fit", "peak"),
    ("all reciprocal", g0, "cyto", "peak_fit"),
]:
    sens.append(dict(group=group, **row(frame[meas], frame[signal] >= 3, 5)))
print(write(sens, "qc_sensitivity").to_string(index=False))
rows = []
mouse_scan = []
for t, f in b.groupby("minute"):
    y = f.mRNA.to_numpy()
    z = (f.active_sites > 0).to_numpy()
    v = row(y, z, 5)
    j = v["high_pos"]
    k = v["low_pos"]
    pv = fisher_exact([[j, v["high"] - j], [k, v["low"] - k]], alternative="two-sided").pvalue
    mat = summat(y, z)[:, :4].astype(int)
    ix = rng.integers(0, len(y), size=(boot, len(y)))
    n, pos, h, hpos = mat[ix].sum(axis=1).T
    a, c = quant(hpos / h - pos / n)
    rows.append(dict(minute=t, **v, low95=a, high95=c, fisher_twosided=pv))
    for thr in range(1, 101):
        mouse_scan.append(dict(minute=t, m=thr, **row(y, z, thr)))
mr = write(rows, "mouse_primary")
print(mr.to_string(index=False))
write(mouse_scan, "mouse_thresholds")
# Comparative panels
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#17334a",
        "axes.labelcolor": "#17334a",
        "axes.edgecolor": "#9badb4",
        "xtick.color": "#304256",
        "ytick.color": "#304256",
    }
)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1, 1.18]})
colors = ["#00766c", "#1869ac", "#ab4f14", "#70447e"]
for i, ((idx, t), col) in enumerate(
    zip(scan.query("signal_threshold==3 and m<=10").groupby("rep"), colors)
):
    ax[0].plot(
        t.m, 100 * t["diff"], color=col, label="Set " + str(idx), lw=1.5, marker="o", ms=3.3
    )
ax[0].axvline(5, c="#738996", ls=":", lw=1, zorder=-1)
ax[0].legend(
    frameon=False, ncol=2, fontsize=7.5, loc="lower left", columnspacing=0.9, handlelength=1.3
)
ax[0].set_xticks(range(1, 11))
ax[0].set_xlabel("Cytoplasmic count threshold $m$")
ax[0].set_title("a   GAL10 in G1 yeast", loc="left", fontsize=10, fontweight="bold")
ax[0].set_ylabel("Enrichment (percentage points)")
ax[0].set_ylim(-2.2, 8.0)
ax[0].grid(axis="y", color="#e1e7eb", lw=0.55)
d = pd.concat([yr.iloc[:4], mr], ignore_index=True)
for i, r in d.iterrows():
    y = 7 - i
    col = colors[i] if i < 4 else ("#15344e" if i == 4 else "#738996")
    ax[1].plot([100 * r.low95, 100 * r.high95], [y, y], lw=1.5, color=col)
    ax[1].plot(r["diff"] * 100, y, "o", mfc=col if i < 5 else "white", mec=col, ms=4.3)
ax[1].set_yticks(
    range(7, -1, -1),
    ["Set " + str(i + 1) for i in range(4)] + ["Basal", "5 min", "15 min", "25 min"],
)
ax[1].set_xlabel("Enrichment (percentage points)")
ax[1].set_title("b   Fixed threshold $m=5$", loc="left", fontsize=10, fontweight="bold")
ax[1].axhline(3.5, color="#c5d0d5", lw=0.8)
ax[1].set_ylim(-0.6, 7.6)
ax[1].text(
    0.96, 0.91, "GAL10", transform=ax[1].transAxes, ha="right", color="#456073", fontsize=8
)
ax[1].text(
    0.96, 0.09, "Npas4", transform=ax[1].transAxes, ha="right", color="#456073", fontsize=8
)
ax[1].set_xlim(-1, max(100 * d.high95) + 1)
ax[1].set_axisbelow(True)
ax[1].grid(axis="x", color="#e1e7eb", lw=0.55)
ax[0].axhline(0, color="#73909d", lw=0.85)
ax[1].axvline(0, color="#73909d", lw=0.85)
fig.tight_layout(pad=0.5, w_pad=1.35)
fig.savefig(base.parent / "measured.pdf")
