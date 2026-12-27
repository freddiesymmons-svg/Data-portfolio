"""Study 2 - TuneUp (pitch optimisation) on 9 turbines from 14 Mar 2024.

DATA VINTAGE: dataset v1.0.0 only (SCADA to 31 Aug 2024) - the same data RES used.
RES published: P50 +1.1%, 90% CI +0.2% to +2.0%, using these 5.5 months of
post-upgrade data.

What we add
  1. A different baseline: the 9.5 months immediately before TuneUp
     (Jun 2023 - 14 Mar 2024, after every AeroUp install) instead of the same
     months of 2023.
  2. Placebo-corrected inference: every one of the 12 untreated turbines is run
     through the identical pipeline as a fake 'test'. The TuneUp effect is
     estimated as  mean(treated) - mean(placebo), which also removes any common
     drift that affects all turbines. A JOINT moving-block bootstrap (same weeks
     resampled for all 21 turbines) gives a valid CI despite shared references.
  3. Where on the power curve the gain occurs.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load_panel, FIG_DIR, META_DIR, PQ_DIR, RESULTS_DIR, TUNEUP_TEST, TURBINES
from uplift import (WS_BINS, Panel, _fit, _lt_ratio, binned_side_by_side, features, frame, lt_weights,
                    ml_counterfactual, naive_own_anemometer, week_blocks)

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
UNTREATED = [t for t in TURBINES if t not in TUNEUP_TEST]

meta = pd.read_csv(META_DIR / "Hill_of_Towie_turbine_metadata.csv", encoding="utf-8-sig")
xy = meta.set_index("Turbine Name")[["Latitude", "Longitude"]]
X = (xy["Longitude"] - xy["Longitude"].mean()) * 111.32e3 * np.cos(np.deg2rad(57.5))
Yc = (xy["Latitude"] - xy["Latitude"].mean()) * 110.57e3
dist = pd.DataFrame(np.hypot(X.values[:, None] - X.values[None], Yc.values[:, None] - Yc.values[None]),
                    index=xy.index, columns=xy.index)


def refs_for(t, k=4):
    d = dist[t].drop(t).loc[[u for u in UNTREATED if u != t]].sort_values()
    return list(d.index[:k])


def tmask(P, a, b):
    return (P.idx >= pd.Timestamp(a)) & (P.idx < pd.Timestamp(b))


PRE = ("2023-06-01", "2024-03-14 07:00")
POST = {"T21": ("2024-05-07", "2024-09-01")}
POST_DEFAULT = ("2024-03-15", "2024-09-01")      # TuneUp ON, 9 turbines only (v1 data end 31 Aug 2024)
POST_RES = ("2024-03-15", "2024-09-01")
# v1.0.0 data end on 31 Aug 2024: no later windows exist in this vintage.

if __name__ == "__main__":
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    long = load_panel(start="2023-05-01")
    P = Panel(long)
    allnorm = P.normal.all(axis=1).values
    w_lt = lt_weights(np.nanmean(P.ws.values[allnorm], axis=1))

    data, rows = {}, []
    for t in TURBINES:
        refs = refs_for(t)
        post_w = POST.get(t, POST_DEFAULT)
        pre = frame(P, t, refs, tmask(P, *PRE))
        post = frame(P, t, refs, tmask(P, *post_w))
        data[t] = (pre, post)
        r = ml_counterfactual(pre, post, w_lt)
        post_res = post[post.index < POST_RES[1]]
        r_res = ml_counterfactual(pre, post_res, w_lt, cv=False)
        rows.append(dict(turbine=t, group="TuneUp" if t in TUNEUP_TEST else "untreated (placebo)",
                         refs=",".join(refs), uplift_lt=r.uplift_lt * 100, uplift_raw=r.uplift * 100,
                         uplift_RESwindow=r_res.uplift_lt * 100,
                         binned_lt=binned_side_by_side(pre, post, w_lt) * 100,
                         naive_own_anemo=naive_own_anemometer(pre, post, w_lt) * 100,
                         pre_cv_bias=r.pre_cv_bias * 100, n_pre=r.n_pre, n_post=r.n_post))
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)

    # ---- joint block bootstrap: same weeks for every turbine in each replicate
    rng = np.random.default_rng(2024)
    all_pre_weeks = np.unique(np.concatenate([week_blocks(d[0].index) for d in data.values()]))
    all_post_weeks = np.unique(np.concatenate([week_blocks(d[1].index) for d in data.values()]))
    B = []
    for b in range(n_boot):
        wp = rng.choice(all_pre_weeks, len(all_pre_weeks)); wq = rng.choice(all_post_weeks, len(all_post_weeks))
        cp, cq = pd.Series(wp).value_counts(), pd.Series(wq).value_counts()
        est = {}
        for t, (pre, post) in data.items():
            rp = np.repeat(np.arange(len(pre)), pd.Series(week_blocks(pre.index)).map(cp).fillna(0).astype(int).values)
            rq = np.repeat(np.arange(len(post)), pd.Series(week_blocks(post.index)).map(cq).fillna(0).astype(int).values)
            pb, qb = pre.iloc[rp], post.iloc[rq]
            f = features(pb)
            m = _fit(pb, f)
            est[t] = _lt_ratio(qb["y"].values, m.predict(qb[f]), qb["ref_ws"].values, w_lt) * 100
        B.append(est)
        print(f"boot {b + 1}/{n_boot}", flush=True)
    B = pd.DataFrame(B)
    treated_mean = B[TUNEUP_TEST].mean(axis=1)
    placebo_mean = B[UNTREATED].mean(axis=1)
    effect = treated_mean - placebo_mean
    res = res.merge(pd.DataFrame({"turbine": B.columns, "boot_lo": B.quantile(0.05).values,
                                  "boot_hi": B.quantile(0.95).values}), on="turbine")
    res.round(2).to_csv(RESULTS_DIR / "S2_tuneup.csv", index=False)
    B.to_csv(RESULTS_DIR / "S2_tuneup_bootstrap.csv", index=False)

    tr, pl = res[res.group == "TuneUp"], res[res.group != "TuneUp"]
    point = tr.uplift_lt.mean() - pl.uplift_lt.mean()
    out = ["# Study 2 - TuneUp (auto-generated by 04_tuneup.py)\n",
           f"Pre-period {PRE[0]} to {PRE[1]}; ON window 2024-03-15 to 2024-08-31 (T21 from 2024-05-07; v1.0.0 data end). "
           f"{n_boot} joint block-bootstrap replicates (7-day blocks).\n",
           res.drop(columns=["refs"]).round(2).to_markdown(index=False) + "\n",
           "## Headline\n",
           f"- Mean uplift, 9 TuneUp turbines: {tr.uplift_lt.mean():+.2f}%  "
           f"(RES window only: {tr.uplift_RESwindow.mean():+.2f}%)",
           f"- Mean 'uplift', 12 untreated placebo turbines: {pl.uplift_lt.mean():+.2f}% "
           f"(SD {pl.uplift_lt.std():.2f}%)  (RES window: {pl.uplift_RESwindow.mean():+.2f}%)",
           f"- **Placebo-corrected TuneUp effect: {point:+.2f}%  (90% CI {effect.quantile(0.05):+.2f}% to "
           f"{effect.quantile(0.95):+.2f}%)**",
           f"- RES-window placebo-corrected: {tr.uplift_RESwindow.mean() - pl.uplift_RESwindow.mean():+.2f}%",
           f"- Share of bootstrap replicates with effect > 0: {(effect > 0).mean() * 100:.0f}%\n"]

    # ---- where on the power curve? pooled actual/predicted by reference wind-speed bin
    prof = []
    for t, (pre, post) in data.items():
        f = features(pre); m = _fit(pre, f)
        q = post.assign(pred=m.predict(post[f]), b=np.digitize(post["ref_ws"], WS_BINS) - 1, turbine=t)
        prof.append(q[["turbine", "b", "y", "pred"]])
    prof = pd.concat(prof)
    prof["group"] = np.where(prof.turbine.isin(TUNEUP_TEST), "TuneUp", "placebo")
    g = prof.groupby(["group", "b"]).agg(y=("y", "sum"), pred=("pred", "sum"), n=("y", "size"))
    g["ratio"] = (g.y / g.pred - 1) * 100
    gg = g["ratio"].unstack(0)
    gg = gg[(g["n"].unstack(0) > 300).all(axis=1)]
    gg["TuneUp minus placebo"] = gg["TuneUp"] - gg["placebo"]
    gg.index = [f"{int(WS_BINS[i])}-{int(WS_BINS[i] + 1)} m/s" for i in gg.index]
    out.append("## Uplift by reference wind speed (post period, pooled)\n\n" + gg.round(2).to_markdown() + "\n")
    open(RESULTS_DIR / "S2_tuneup.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))

    # ---- figures
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axs[0]
    o = res.sort_values("uplift_lt")
    cols = ["#d94801" if g == "TuneUp" else "#9ecae1" for g in o.group]
    ax.barh(o.turbine, o.uplift_lt, color=cols,
            xerr=[o.uplift_lt - o.boot_lo, o.boot_hi - o.uplift_lt], capsize=2, error_kw=dict(lw=0.7))
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Estimated energy uplift vs counterfactual (%), 90% CI")
    ax.set_title("TuneUp turbines (orange) vs untreated placebos (blue)", fontsize=10)
    ax = axs[1]
    ax.hist(effect, bins=20, color="#fd8d3c", alpha=0.8)
    ax.axvline(point, color="#7f2704", lw=2, label=f"Placebo-corrected effect {point:+.2f}%")
    ax.axvspan(0.2, 2.0, color="#c6dbef", alpha=0.5, label="RES published 90% CI")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("TuneUp effect (%), bootstrap distribution"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "S2_tuneup.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    xs = np.arange(len(gg))
    ax.bar(xs, gg["TuneUp minus placebo"], color="#d94801")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(xs); ax.set_xticklabels(gg.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Uplift, TuneUp minus placebo (%)")
    ax.set_title("Where on the power curve does TuneUp add energy?", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_DIR / "S2_tuneup_by_windspeed.png"); plt.close(fig)
