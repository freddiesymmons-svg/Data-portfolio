"""Part A - What drives NSW peak demand, and is the relationship changing?

Outputs (figures/ and results/):
  A1 demand vs temperature by era (the U-curve and how it has moved)
  A2 year-by-year temperature sensitivity with 95% confidence intervals
  A3 the changing daily shape: midday collapse and later peaks
  A4 which locations' weather actually matters (learned vs population weights)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import nnls

from config import DATA_END, FIG_DIR, PROCESSED_DIR, RESULTS_DIR, SITES

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
df = pd.read_parquet(PROCESSED_DIR / "features_daily.parquet")
df = df[df.index < DATA_END]
work = df[(df.dow < 5) & (df.is_hol == 0) & (df.xmas == 0)].copy()   # ordinary working days
out = []

# ---------------------------------------------------------------- A1
eras = [(2010, 2013), (2014, 2017), (2018, 2021), (2022, 2026)]
cols = ["#9ecae1", "#4292c6", "#08519c", "#d94801"]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for (a, b), c in zip(eras, cols):
    s = work[(work.index.year >= a) & (work.index.year <= b)]
    ax.scatter(s["act_pw_tmean"], s["peak_mw"] / 1000, s=3, alpha=0.15, color=c)
    lo = sm.nonparametric.lowess(s["peak_mw"] / 1000, s["act_pw_tmean"], frac=0.3)
    ax.plot(lo[:, 0], lo[:, 1], color=c, lw=2.4, label=f"{a}-{b}")
ax.set_xlabel("Population-weighted daily mean temperature (°C)")
ax.set_ylabel("Daily peak demand (GW)")
ax.set_title("NSW peak demand vs temperature, working days (LOWESS by era)")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG_DIR / "A1_demand_vs_temperature_by_era.png"); plt.close(fig)

# ---------------------------------------------------------------- A2
# Per-year model:  peak = a + b_h*HDD16 + b_c*CDD21 + day-of-week effects
rows = []
for y in range(2010, 2026):   # 2026 has only Jan-Feb in this vintage: too short for a yearly fit
    s = df[(df.index.year == y) & (df.is_hol == 0) & (df.xmas == 0)]
    X = pd.get_dummies(s["dow"].astype(int), prefix="d", drop_first=True).astype(float)
    X["hdd"] = s["act_hdd"]; X["cdd"] = s["act_cdd"]
    X = sm.add_constant(X)
    fit = sm.OLS(s["peak_mw"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    ci = fit.conf_int()
    rows.append(dict(year=y, n=len(s),
                     heat_sens=fit.params["hdd"], heat_lo=ci.loc["hdd", 0], heat_hi=ci.loc["hdd", 1],
                     cool_sens=fit.params["cdd"], cool_lo=ci.loc["cdd", 0], cool_hi=ci.loc["cdd", 1],
                     base=fit.params["const"], base_lo=ci.loc["const", 0], base_hi=ci.loc["const", 1],
                     r2=fit.rsquared))
sens = pd.DataFrame(rows).set_index("year")
sens.round(1).to_csv(RESULTS_DIR / "A2_yearly_sensitivity.csv")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (k, lab, c) in zip(axs, [("base", "Weather-neutral Monday peak (MW)", "#555"),
                                 ("heat_sens", "Heating sensitivity (MW per °C below 16°C)", "#2171b5"),
                                 ("cool_sens", "Cooling sensitivity (MW per °C above 21°C)", "#d94801")]):
    ax.errorbar(sens.index, sens[k], yerr=[sens[k] - sens[f"{k.split('_')[0]}_lo"],
                                           sens[f"{k.split('_')[0]}_hi"] - sens[k]],
                fmt="o-", color=c, capsize=2, ms=4)
    ax.set_title(lab, fontsize=9); ax.set_xticks(range(2010, 2027, 4))
fig.suptitle("Year-by-year weather sensitivity of NSW daily peak demand (95% CI, HAC errors)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG_DIR / "A2_yearly_sensitivity.png"); plt.close(fig)

# formal test: has cooling sensitivity changed? pooled model with era interaction
p = df[(df.is_hol == 0) & (df.xmas == 0)].copy()
p["late"] = (p.index.year >= 2022).astype(float)
X = pd.get_dummies(p["dow"].astype(int), prefix="d", drop_first=True).astype(float)
X["t"] = p["t_years"]
for v in ("hdd", "cdd"):
    X[v] = p[f"act_{v}"]; X[f"{v}_x_late"] = p[f"act_{v}"] * p["late"]
X = sm.add_constant(X)
pooled = sm.OLS(p["peak_mw"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
out.append("## A2 pooled test: did sensitivity change from 2022 onward? (HAC SEs)\n")
for v in ("hdd", "cdd", "hdd_x_late", "cdd_x_late", "t"):
    out.append(f"- {v}: {pooled.params[v]:.1f} MW (95% CI {pooled.conf_int().loc[v,0]:.1f} to "
               f"{pooled.conf_int().loc[v,1]:.1f}), p = {pooled.pvalues[v]:.3g}")

# ---------------------------------------------------------------- A3
hh = pd.read_parquet(PROCESSED_DIR / "demand_halfhourly.parquet")
hh = hh[hh.index < pd.Timestamp(DATA_END) + pd.Timedelta("30min")]
hh["start"] = hh.index - pd.Timedelta("30min")
hh["date"] = hh["start"].dt.normalize()
hh["tod"] = hh["start"].dt.hour + hh["start"].dt.minute / 60
hh = hh.join(df[["dow", "is_hol"]], on="date")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, months, name in [(axs[0], [12, 1, 2], "Summer (Dec-Feb)"), (axs[1], [6, 7, 8], "Winter (Jun-Aug)")]:
    for y, c in zip([2012, 2016, 2020, 2023, 2025], ["#c6dbef", "#6baed6", "#2171b5", "#08306b", "#d94801"]):
        s = hh[(hh["date"].dt.year == y) & hh["date"].dt.month.isin(months) & (hh.dow < 5) & (hh.is_hol == 0)]
        if len(s) == 0:
            continue
        prof = s.groupby("tod")["demand_mw"].mean() / 1000
        ax.plot(prof.index, prof.values, color=c, lw=2, label=str(y))
    ax.set_title(f"{name}: average working-day profile", fontsize=10); ax.set_xlabel("Hour of day (AEST)")
    ax.set_xticks(range(0, 25, 3))
axs[0].set_ylabel("Operational demand (GW)"); axs[1].legend(frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(FIG_DIR / "A3_daily_profile_shift.png"); plt.close(fig)

shape = df.groupby(df.index.year).agg(midday_gw=("midday_mw", "mean"), evening_gw=("evening_mw", "mean"),
                                       peak_hour_median=("peak_hour", "median"),
                                       share_peak_after_5pm=("peak_hour", lambda x: (x >= 17).mean()),
                                       annual_max_gw=("peak_mw", "max"),
                                       energy_twh=("energy_gwh", "sum"))
shape[["midday_gw", "evening_gw", "annual_max_gw"]] /= 1000
shape["energy_twh"] /= 1000
shape.round(3).to_csv(RESULTS_DIR / "A3_daily_shape_by_year.csv")
# which season sets the annual peak?
ann = df.groupby(df.index.year)["peak_mw"].idxmax()
shape["annual_peak_date"] = ann.dt.date.values
shape.round(3).to_csv(RESULTS_DIR / "A3_daily_shape_by_year.csv")

# ---------------------------------------------------------------- A4
# Whose weather matters? Out-of-sample test (train 2018-2022, test 2023-2026) of
# alternative temperature indices for explaining calendar-adjusted peak demand.
# Degree-day hinges use SITE-SPECIFIC thresholds (each site's own 75th percentile
# of Tmax and 25th percentile of Tmin) so that mild and harsh climates compare fairly.
s = df[(df.index >= "2018-01-01") & (df.is_hol == 0) & (df.xmas == 0)].dropna(
    subset=[f"act_{k}_tmax" for k in SITES]).copy()
Xc = pd.get_dummies(s["dow"].astype(int), prefix="d", drop_first=True).astype(float)
Xc = sm.add_constant(Xc.join(s[["s1", "c1", "s2", "c2", "t_years"]]))
tr_mask = s.index < "2023-01-01"
cal = sm.OLS(s.loc[tr_mask, "peak_mw"], Xc[tr_mask]).fit()
resid = s["peak_mw"] - cal.predict(Xc)
sites = list(SITES)


def hinges(k):
    tx, tn = s[f"act_{k}_tmax"], s[f"act_{k}_tmin"]
    hi, lo = tx[tr_mask].quantile(0.75), tn[tr_mask].quantile(0.25)
    return np.column_stack([(tx - hi).clip(lower=0), (tx - hi).clip(lower=0) ** 2,
                            (lo - tn).clip(lower=0), (lo - tn).clip(lower=0) ** 2])


def oos_r2(Z):
    Z1 = sm.add_constant(Z)
    f = sm.OLS(resid[tr_mask].values, Z1[tr_mask]).fit()
    e = resid[~tr_mask].values - f.predict(Z1[~tr_mask])
    return 1 - (e ** 2).sum() / ((resid[~tr_mask] - resid[~tr_mask].mean()) ** 2).sum(), np.abs(e).mean()


rows = []
for k in sites:
    r2, mae = oos_r2(hinges(k)); rows.append(dict(index=k, oos_r2=r2, oos_mae_mw=mae))
pop = np.array([SITES[k][2] for k in sites]); pop = pop / pop.sum()


def index_from(w):
    tx = sum(w[i] * s[f"act_{k}_tmax"] for i, k in enumerate(sites))
    tn = sum(w[i] * s[f"act_{k}_tmin"] for i, k in enumerate(sites))
    hi, lo = tx[tr_mask].quantile(0.75), tn[tr_mask].quantile(0.25)
    return np.column_stack([(tx - hi).clip(lower=0), (tx - hi).clip(lower=0) ** 2,
                            (lo - tn).clip(lower=0), (lo - tn).clip(lower=0) ** 2])


for name, w in [("POPULATION-WEIGHTED (used in models)", pop), ("equal weights", np.ones(len(sites)) / len(sites))]:
    r2, mae = oos_r2(index_from(w)); rows.append(dict(index=name, oos_r2=r2, oos_mae_mw=mae))
allz = np.column_stack([hinges(k) for k in sites])
r2, mae = oos_r2(allz); rows.append(dict(index="all 12 sites as separate regressors (48 terms)", oos_r2=r2, oos_mae_mw=mae))
# learned non-negative weights on the training years only
C = np.column_stack([(s[f"act_{k}_tmax"] - s[f"act_{k}_tmax"][tr_mask].quantile(0.75)).clip(lower=0) for k in sites])
H = np.column_stack([(s[f"act_{k}_tmin"][tr_mask].quantile(0.25) - s[f"act_{k}_tmin"]).clip(lower=0) for k in sites])
A = np.column_stack([C, H, np.ones(len(s)), -np.ones(len(s))])
coef, _ = nnls(A[tr_mask], resid[tr_mask].values)
wc, wh = coef[:len(sites)], coef[len(sites):2 * len(sites)]
pred = A[~tr_mask] @ coef
e = resid[~tr_mask].values - pred
rows.append(dict(index="learned non-negative site weights (NNLS)",
                 oos_r2=1 - (e ** 2).sum() / ((resid[~tr_mask] - resid[~tr_mask].mean()) ** 2).sum(),
                 oos_mae_mw=np.abs(e).mean()))
lw = pd.DataFrame(rows).set_index("index").sort_values("oos_r2", ascending=False)
lw.round(3).to_csv(RESULTS_DIR / "A4_whose_weather.csv")
learned = pd.DataFrame({"population_share": pop, "learned_hot_weight": wc / max(wc.sum(), 1e-9),
                        "learned_cold_weight": wh / max(wh.sum(), 1e-9)}, index=sites)

fig, ax = plt.subplots(figsize=(8, 4.2))
cols_ = ["#d94801" if "POPULATION" in i else "#08519c" if i in sites else "#6baed6" for i in lw.index]
ax.barh(lw.index[::-1], lw["oos_r2"].values[::-1], color=cols_[::-1])
ax.set_xlabel("Out-of-sample R² for weather-driven part of peak demand (test Jan 2023 - Feb 2026)")
ax.set_title("Whose temperature explains NSW demand best?", fontsize=10)
ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "A4_whose_weather.png"); plt.close(fig)
lw_md = lw.round(3).to_markdown() + "\n\nLearned NNLS weights (training years):\n\n" + learned.round(3).to_markdown()

with open(RESULTS_DIR / "A_drivers_summary.md", "w", encoding="utf-8") as f:
    f.write("# Part A results (auto-generated by 03_drivers.py)\n\n")
    f.write("## A2 yearly sensitivity\n\n" + sens.round(1).to_markdown() + "\n\n")
    f.write("\n".join(out) + "\n\n")
    f.write("## A3 daily shape by year\n\n" + shape.round(3).to_markdown() + "\n\n")
    f.write("## A4 whose weather matters (out-of-sample)\n\n" + lw_md + "\n")
print(open(RESULTS_DIR / "A_drivers_summary.md", encoding="utf-8").read())
