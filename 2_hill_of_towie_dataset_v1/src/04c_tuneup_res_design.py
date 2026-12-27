"""Study 2c - TuneUp re-run with RES's exact study design, plus 'design placebos'.

Why: our long-window, placebo-corrected TuneUp estimate (~0%) differs from RES's
+1.1%. Before claiming anything we must check whether the gap comes from the DATA
or from the DESIGN. RES's design (wind_up_config/HoT_PitchTuneUp2024_*.yaml):
  * post  = 2024-03-14 17:00 -> 2024-08-31 (5.5 months, spring-summer)
  * pre   = the same calendar window one year earlier (2023-03-14 -> 2023-08-31),
            excluding each turbine's AeroUp works that were still running in spring 2023
  * three zones, each with its own fixed reference turbines:
        south T02 T03 T06 T08 vs T01 T04 T05 T07
        north T09 T13          vs T11 T12 T14
        east  T16 T20 T21      vs T17 T18 T19
What we do:
  A. Replicate that design with our estimator (LightGBM counterfactual, LT-weighted).
  B. Space placebo: each reference turbine re-run as a fake 'test' against the
     other references in its zone (same design, same dates).
  C. Time placebo ('design placebo'): run the IDENTICAL design (same 9 turbines,
     same zone references, same calendar windows) with a fake upgrade date in
     2017, 2018, 2019, 2020 and 2021, years in which nothing was done to any of the
     9 turbines. The spread of those 5 fake results is the design's own noise floor.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load_panel, FIG_DIR, META_DIR, PQ_DIR, RESULTS_DIR
from uplift import Panel, binned_side_by_side, frame, lt_weights, ml_counterfactual

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

ZONES = {"south": (["T02", "T03", "T06", "T08"], ["T01", "T04", "T05", "T07"]),
         "north": (["T09", "T13"], ["T11", "T12", "T14"]),
         "east": (["T16", "T20", "T21"], ["T17", "T18", "T19"])}
aero = pd.read_csv(META_DIR / "Hill_of_Towie_AeroUp_install_dates.csv", parse_dates=[1, 2]).set_index("Turbine")


def windows(year):
    """(pre, post) for a fake or real upgrade on 14 Mar of `year`, RES calendar."""
    return ((f"{year - 1}-03-14 17:00", f"{year - 1}-09-01"), (f"{year}-03-14 17:00", f"{year}-09-01"))


def valid_mask(P, turbines):
    """Exclude each turbine's AeroUp works (first date -> last date + 1 day)."""
    ok = np.ones(len(P.idx), bool)
    for t in turbines:
        a, b = aero.loc[t].iloc[0], aero.loc[t].iloc[1] + pd.Timedelta(days=1)
        ok &= ~((P.idx >= a) & (P.idx < b))
    return ok


def run(P, w_lt, test, refs, year):
    (a0, a1), (b0, b1) = windows(year)
    ex = valid_mask(P, [test] + refs)
    pre = frame(P, test, refs, (P.idx >= pd.Timestamp(a0)) & (P.idx < pd.Timestamp(a1)), ex)
    post = frame(P, test, refs, (P.idx >= pd.Timestamp(b0)) & (P.idx < pd.Timestamp(b1)), ex)
    if len(pre) < 2000 or len(post) < 2000:
        return dict(uplift=np.nan, binned=np.nan, n_pre=len(pre), n_post=len(post))
    r = ml_counterfactual(pre, post, w_lt, cv=False)
    return dict(uplift=r.uplift_lt * 100, binned=binned_side_by_side(pre, post, w_lt) * 100,
                n_pre=len(pre), n_post=len(post))


if __name__ == "__main__":
    long = load_panel(start="2016-03-01")
    P = Panel(long)
    allnorm = P.normal.all(axis=1).values
    w_lt = lt_weights(np.nanmean(P.ws.values[allnorm], axis=1))

    rows = []
    for year in [2017, 2018, 2019, 2020, 2021, 2024]:
        for z, (tests, refs) in ZONES.items():
            for t in tests:
                rows.append(dict(year=year, zone=z, turbine=t, role="test", **run(P, w_lt, t, refs, year)))
            if year == 2024:   # space placebos: leave-one-out among the references
                for r in refs:
                    rows.append(dict(year=year, zone=z, turbine=r, role="ref (placebo)",
                                     **run(P, w_lt, r, [x for x in refs if x != r], year)))
        print(year, "done", flush=True)
    R = pd.DataFrame(rows)
    R.round(3).to_csv(RESULTS_DIR / "S2c_tuneup_res_design.csv", index=False)

    tests = R[R.role == "test"]
    by_year = tests.groupby("year").agg(mean_ml=("uplift", "mean"), mean_binned=("binned", "mean"),
                                        n_turbines=("uplift", "count"))
    real = by_year.loc[2024, "mean_ml"]
    fake = by_year.drop(2024)["mean_ml"]
    plac = R[(R.year == 2024) & (R.role != "test")]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar([str(y) for y in fake.index], fake.values, color="#bdbdbd", label="Fake upgrade (nothing changed)")
    ax.bar(["2024\n(real)"], [real], color="#d94801", label="Real TuneUp, RES design")
    ax.axhline(1.1, color="k", ls="--", lw=0.8); ax.text(-0.4, 1.17, "RES published +1.1%", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Mean 'uplift' of the 9 turbines (%)")
    ax.set_title("TuneUp with RES's design vs the same design in years with no upgrade", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "S2c_design_placebo.png"); plt.close(fig)

    out = ["# Study 2c - TuneUp with RES's exact design (auto-generated)\n",
           "RES design: post 14 Mar-31 Aug, pre = same window a year earlier, AeroUp works excluded, "
           "zone-specific references. Our estimator: LightGBM counterfactual, long-term weighted.\n",
           "## Mean of the 9 TuneUp turbines, real year and fake years\n",
           by_year.round(2).to_markdown() + "\n",
           f"- Real (2024): **{real:+.2f}%** (binned: {by_year.loc[2024, 'mean_binned']:+.2f}%)",
           f"- Fake years: mean {fake.mean():+.2f}%, SD {fake.std():.2f}%, range {fake.min():+.2f} to {fake.max():+.2f}%",
           f"- Real result in fake-year SD units: {(real - fake.mean()) / fake.std():+.2f}",
           f"- Space placebos 2024 (refs vs other refs): mean {plac.uplift.mean():+.2f}%, SD {plac.uplift.std():.2f}%, "
           f"n = {plac.uplift.notna().sum()}",
           f"- Placebo-corrected 2024 (tests minus refs): {real - plac.uplift.mean():+.2f}%\n",
           "## All runs\n", R.round(2).to_markdown(index=False)]
    open(RESULTS_DIR / "S2c_tuneup_res_design.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out[:12]))
