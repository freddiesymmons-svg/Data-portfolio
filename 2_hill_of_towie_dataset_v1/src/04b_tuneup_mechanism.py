"""Study 2b - TuneUp: can we SEE the change, and does the gain persist month by month?

1. Mechanism check. TuneUp is a pitch-control change. If it was applied (and
   stayed applied), the blade pitch angle at a given operating point should
   shift on 14 Mar 2024 for the 9 test turbines and not for the 12 others.
   We track the median pitch angle in a fixed partial-load band each week.
2. Monthly uplift. For each turbine and month: actual / counterfactual energy.
   Pre-period months use out-of-fold predictions (4 blocked folds) so that they
   are a fair 'no-effect' comparison. The TuneUp effect each month is the
   treated mean minus the placebo mean.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load_panel, FIG_DIR, PQ_DIR, RESULTS_DIR, TUNEUP_TEST, TURBINES
from uplift import Panel, _fit, features, frame, week_blocks

import importlib
tu = importlib.import_module("04_tuneup")
rd = importlib.import_module("04c_tuneup_res_design")   # for AeroUp-works exclusion mask

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
UNTREATED = tu.UNTREATED

if __name__ == "__main__":
    long = load_panel(columns=["ts", "turbine", "power", "ws", "ws_sd", "pitch", "normal", "normal_ref",
                                    "farm_dir", "era_p", "era_temp", "era_ws", "temp"], start="2022-07-01")

    # ---------------- 1. pitch mechanism
    band = long[long.normal & long.power.between(600, 1400)].copy()
    band["week"] = band.ts.dt.to_period("W").dt.start_time
    band["group"] = np.where(band.turbine.isin(TUNEUP_TEST), "TuneUp", "untreated")
    wk = band.groupby(["group", "week"])["pitch"].median().unstack(0)
    pre_lvl = wk[(wk.index >= "2023-06-01") & (wk.index < "2024-03-11")].mean()
    shift = (wk - pre_lvl)
    per_turb = band.assign(post=band.ts >= "2024-03-15").groupby(["turbine", "post"])["pitch"].median().unstack()
    per_turb["shift_deg"] = per_turb[True] - per_turb[False]
    per_turb["group"] = np.where(per_turb.index.isin(TUNEUP_TEST), "TuneUp", "untreated")
    yr = band.assign(y=band.ts.dt.year).groupby(["group", "y"])["pitch"].median().unstack(0)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(shift.index, shift["TuneUp"], color="#d94801", label="TuneUp turbines")
    ax.plot(shift.index, shift["untreated"], color="#6baed6", label="Untreated turbines")
    ax.axvline(pd.Timestamp("2024-03-14"), color="k", ls="--", lw=0.8)
    ax.set_ylabel("Median pitch change vs pre-period (deg)")
    ax.set_title("Mechanism check: blade pitch at 600-1400 kW, weekly median", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "S2b_pitch_mechanism.png"); plt.close(fig)

    # ---------------- 2. monthly uplift (pre months out-of-fold)
    P = Panel(long)
    rows = []
    for t in TURBINES:
        refs = tu.refs_for(t)
        post_w = tu.POST.get(t, tu.POST_DEFAULT)
        pre = frame(P, t, refs, tu.tmask(P, *tu.PRE))
        post = frame(P, t, refs, tu.tmask(P, *post_w))
        # spring 2023 = RES's baseline window; predicted out-of-sample, AeroUp works excluded
        early = frame(P, t, refs, tu.tmask(P, "2023-03-14 17:00", tu.PRE[0]), rd.valid_mask(P, [t] + refs))
        f = features(pre)
        m = _fit(pre, f)
        post = post.assign(pred=m.predict(post[f]))
        early = early.assign(pred=m.predict(early[f]))
        fold = week_blocks(pre.index) // 8 % 4
        pre = pre.assign(pred=np.nan)
        for k in range(4):
            mk = _fit(pre[fold != k], f)
            pre.loc[fold == k, "pred"] = mk.predict(pre.loc[fold == k, f])
        d = pd.concat([early, pre, post])
        g = d.groupby(d.index.to_period("M")).agg(y=("y", "sum"), pred=("pred", "sum"), n=("y", "size"))
        g["uplift"] = (g.y / g.pred - 1) * 100
        g["turbine"] = t
        rows.append(g.reset_index())
    M = pd.concat(rows)
    M = M[M.n >= 300]
    M["group"] = np.where(M.turbine.isin(TUNEUP_TEST), "TuneUp", "placebo")
    eff = M.groupby(["index", "group"])["uplift"].mean().unstack()
    eff["effect"] = eff["TuneUp"] - eff["placebo"]
    sem = M.groupby(["index", "group"])["uplift"].agg(lambda x: x.std() / np.sqrt(len(x))).unstack()
    eff["se"] = np.sqrt(sem["TuneUp"] ** 2 + sem["placebo"] ** 2)
    eff.round(2).to_csv(RESULTS_DIR / "S2b_tuneup_monthly.csv")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = eff.index.to_timestamp()
    ax.bar(x, eff["effect"], width=20, color=np.where(x >= pd.Timestamp("2024-03-01"), "#d94801", "#bdbdbd"))
    ax.errorbar(x, eff["effect"], yerr=1.645 * eff["se"], fmt="none", ecolor="k", lw=0.7)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(pd.Timestamp("2024-03-14"), color="k", ls="--", lw=0.8)
    ax.set_ylabel("TuneUp minus placebo uplift (%)")
    ax.set_title("Monthly TuneUp effect (grey = pre-period, out-of-fold; error bars ~90%)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_DIR / "S2b_tuneup_monthly.png"); plt.close(fig)

    out = ["# Study 2b - TuneUp mechanism and monthly effect (auto-generated)\n",
           "## Pitch angle at 600-1400 kW: median shift after 14 Mar 2024 (deg)\n",
           per_turb[["group", "shift_deg"]].round(3).sort_values("group").to_markdown() + "\n",
           f"- Mean shift: TuneUp {per_turb[per_turb.group == 'TuneUp'].shift_deg.mean():+.3f} deg, "
           f"untreated {per_turb[per_turb.group == 'untreated'].shift_deg.mean():+.3f} deg\n",
           "## Median pitch by calendar year (deg)\n", yr.round(3).to_markdown() + "\n",
           "## Monthly placebo-corrected effect (%)\n", eff.round(2).to_markdown() + "\n",
           f"- Pre-period months: mean effect {eff[eff.index < pd.Period('2024-03', 'M')]['effect'].mean():+.2f}% "
           f"(SD {eff[eff.index < pd.Period('2024-03', 'M')]['effect'].std():.2f})",
           f"- ON (Apr-Aug 2024): {eff[(eff.index >= pd.Period('2024-04', 'M')) & (eff.index <= pd.Period('2024-08', 'M'))]['effect'].mean():+.2f}%"]
    # ---------------- 3. permutation test on the 21 per-turbine results of Study 2
    S2 = pd.read_csv(RESULTS_DIR / "S2_tuneup.csv")
    early_m = eff[(eff.index >= pd.Period("2023-03", "M")) & (eff.index <= pd.Period("2023-07", "M"))]
    out.append("- Spring/early summer 2023 (inside RES's baseline window, outside ours) - TuneUp-group and "
               "placebo-group performance vs model (%): " +
               "; ".join(f"{i}: TuneUp {r.TuneUp:+.2f}, placebo {r.placebo:+.2f}" for i, r in early_m.iterrows()))
    out += ["\n## Permutation test (random relabelling of which 9 of 21 turbines were 'treated', 100k draws)\n",
            "| estimate | effect (%) | one-sided p | Welch 90% CI | smallest effect detectable (perm. 95th pct) |",
            "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    tr = (S2.group == "TuneUp").values
    perms = np.array([rng.permutation(tr) for _ in range(100000)])
    for col in ["uplift_lt", "binned_lt", "naive_own_anemo"]:
        x = S2[col].values
        obs = x[tr].mean() - x[~tr].mean()
        null = (perms * x).sum(1) / tr.sum() - ((~perms) * x).sum(1) / (~tr).sum()
        se = np.sqrt(x[tr].var(ddof=1) / tr.sum() + x[~tr].var(ddof=1) / (~tr).sum())
        out.append(f"| {col} | {obs:+.2f} | {np.mean(null >= obs):.2f} | {obs - 1.645 * se:+.2f} to {obs + 1.645 * se:+.2f} "
                   f"| {np.percentile(null, 95):+.2f} |")
    open(RESULTS_DIR / "S2b_tuneup_mechanism.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))
