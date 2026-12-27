"""Study 2d - How noisy is each TuneUp study design? (null distributions from fake years)

Every candidate design is run on ALL 21 turbines; the estimate is always
    effect = mean(9 TuneUp turbines) - mean(12 never-treated turbines)
(placebo-corrected, so farm-wide weather/drift cancels). Running the identical
design in 2017-2021, when nothing was done to any turbine, gives that design's
null distribution. The real 2024 value is then judged against it.

Designs (pre = same calendar window one year earlier, i.e. season-matched):
  RES calendar   : 14 Mar - 31 Aug    (RES's window; 2023 baseline overlaps AeroUp works)
  summer-matched : 1 Jun - 30 Sep     (clean: all AeroUp works done by 26 May 2023;
                                       TuneUp on, 9 turbines only, until 30 Sep 2024)
References: 4 nearest never-treated turbines (excluding the turbine itself).
AeroUp works are excluded per turbine.
"""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load_panel, FIG_DIR, PQ_DIR, RESULTS_DIR, TUNEUP_TEST, TURBINES
from uplift import Panel, frame, lt_weights, ml_counterfactual

tu = importlib.import_module("04_tuneup")
rd = importlib.import_module("04c_tuneup_res_design")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

DESIGNS = {"RES calendar (14 Mar-31 Aug)": ("03-14 17:00", "09-01"),
           "summer-matched (1 Jun-31 Aug)": ("06-01", "09-01")}
YEARS = [2017, 2018, 2019, 2020, 2021, 2024]

if __name__ == "__main__":
    long = load_panel(start="2016-03-01")
    P = Panel(long)
    allnorm = P.normal.all(axis=1).values
    w_lt = lt_weights(np.nanmean(P.ws.values[allnorm], axis=1))

    rows = []
    for dname, (a, b) in DESIGNS.items():
        for y in YEARS:
            for t in TURBINES:
                refs = tu.refs_for(t)
                if y == 2024 and t == "T21" and a.startswith("03"):
                    continue                      # T21 only got TuneUp on 6 May 2024
                ex = rd.valid_mask(P, [t] + refs)
                pre = frame(P, t, refs, (P.idx >= pd.Timestamp(f"{y - 1}-{a}")) & (P.idx < pd.Timestamp(f"{y - 1}-{b}")), ex)
                post = frame(P, t, refs, (P.idx >= pd.Timestamp(f"{y}-{a}")) & (P.idx < pd.Timestamp(f"{y}-{b}")), ex)
                u = np.nan
                if len(pre) >= 1500 and len(post) >= 1500:
                    u = ml_counterfactual(pre, post, w_lt, cv=False).uplift_lt * 100
                rows.append(dict(design=dname, year=y, turbine=t, treated=t in TUNEUP_TEST, uplift=u,
                                 n_pre=len(pre), n_post=len(post)))
            print(dname, y, flush=True)
    R = pd.DataFrame(rows)
    R.round(3).to_csv(RESULTS_DIR / "S2d_design_null.csv", index=False)

    g = R.groupby(["design", "year", "treated"])["uplift"].mean().unstack()
    g.columns = ["untreated_mean", "tuneup_mean"]
    g["effect"] = g["tuneup_mean"] - g["untreated_mean"]
    gm = R.groupby(["design", "year", "treated"])["uplift"].median().unstack()
    g["effect_median"] = gm[True] - gm[False]
    out = ["# Study 2d - null distribution of each TuneUp design (auto-generated)\n",
           "Effect = mean(TuneUp 9) - mean(never-treated 12). Years 2017-2021: nothing was installed (fake).\n",
           g.round(2).to_markdown() + "\n"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, d in enumerate(DESIGNS):
        e = g.loc[d, "effect"]
        fake, real = e.drop(2024), e.loc[2024]
        z = (real - fake.mean()) / fake.std()
        p_emp = (np.sum(np.abs(fake.values - fake.mean()) >= abs(real - fake.mean())) + 1) / (len(fake) + 1)
        out.append(f"## {d}\n- real 2024 effect **{real:+.2f}%** (median-based {g.loc[(d, 2024), 'effect_median']:+.2f}%)\n"
                   f"- fake years: {', '.join(f'{v:+.2f}' for v in fake)} -> mean {fake.mean():+.2f}%, SD {fake.std():.2f}%\n"
                   f"- real vs fake: {z:+.1f} SD; rank-based p = {p_emp:.2f} (only 5 fake years: coarse)\n")
        ax.scatter([i] * len(fake), fake, color="#bdbdbd", s=40, zorder=3, label="fake years 2017-21" if i == 0 else None)
        ax.scatter([i], [real], color="#d94801", s=80, zorder=4, label="real 2024" if i == 0 else None)
    ax.axhline(1.1, color="k", ls="--", lw=0.8); ax.text(1.35, 1.15, "RES +1.1%", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(DESIGNS))); ax.set_xticklabels(list(DESIGNS), fontsize=9)
    ax.set_xlim(-0.5, len(DESIGNS) - 0.5)
    ax.set_ylabel("TuneUp minus untreated (%)")
    ax.set_title("Placebo-corrected TuneUp effect: real year vs years with no upgrade", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "S2d_design_null.png"); plt.close(fig)
    open(RESULTS_DIR / "S2d_design_null.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))
