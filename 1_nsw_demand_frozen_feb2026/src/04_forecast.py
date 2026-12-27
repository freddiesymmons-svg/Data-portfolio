"""Part B - Day-ahead forecasting of NSW daily peak demand, done honestly.

Question: standing at 13:00 on day D-1, how well can we forecast the peak
half-hourly demand on day D - and how does that compare with AEMO's own
day-ahead (pre-dispatch) forecast issued at the same time?

Design
------
* Rolling origin: the models are re-trained at the start of every month on all
  data available then (minus a 1-day buffer, because the last day's peak is not
  yet known at 13:00), and used to forecast that month. No future data is ever
  used.
* Validation (model choices / tuning): 2022-01 .. 2023-12.
* Test (reported results, touched once): 2024-02-10 .. 2026-02-28 - from the
  start of the ECMWF forecast archive (Feb 2024) to the end of the data
  published by early March 2026 (DATA_END in config.py).

Weather scenarios - the leakage experiment
------------------------------------------
  ORACLE      train on actual weather, test on ACTUAL weather of day D
              (what most tutorials do; impossible in real life)
  NAIVE       train on actual weather, test on day-ahead FORECAST weather
  FC-TRAINED  train and test on forecast weather (only 2021-04+ to learn from)
  AUGMENTED   train on actual weather with realistic forecast errors added
              (errors resampled from 2021+ forecast-minus-actual, matched by
              season) - keeps the long history AND teaches the model how
              uncertain the forecast weather is.
"""
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from config import DATA_END, FIG_DIR, OUT_DIR, PROCESSED_DIR, RESULTS_DIR, SITES

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
RNG = np.random.default_rng(42)

df = pd.read_parquet(PROCESSED_DIR / "features_daily.parquet")
df = df[(df.index >= "2011-01-01") & (df.index < DATA_END)]
Y = "peak_mw"

# Temperature-based variables only: humidity, radiation and cloud are missing from the
# archived GFS forecasts before 2024, so using them would make the scenarios unequal.
WVARS = ["pw_tmax", "pw_tmin", "pw_tmean", "pw_teve", "cdd", "hdd"] + \
        [f"{s}_{v}" for s in SITES for v in ("tmax", "tmin")]
CAL = ["dow", "is_hol", "hol_before", "hol_after", "xmas", "s1", "c1", "s2", "c2", "s3", "c3", "t_years"]
HIST = ["peak_lag2", "peak_lag7", "peak_lag14", "peak_lag364", "peak_mean_2_8", "energy_mean_2_8",
        "midday_mean_2_8", "d1_morning_mean", "d1_morning_max", "act_pw_tmax_lag2"]


def weather_block(src: str) -> pd.DataFrame:
    """Generic weather columns (w_*) from a source: 'act', 'fcgfs' or 'fcec'."""
    b = pd.DataFrame({f"w_{v}": df[f"{src}_{v}"] for v in WVARS}, index=df.index)
    b["w_tmax_lag1"] = df["act_pw_tmax_lag1"] if src == "act" else df[f"{src}_pw_tmax_lag1"]
    return b


def design(src: str) -> pd.DataFrame:
    return pd.concat([weather_block(src), df[CAL + HIST]], axis=1)


# ---------------------------------------------------------------- linear model
def linear_X(X: pd.DataFrame) -> pd.DataFrame:
    L = pd.get_dummies(X["dow"].astype(int), prefix="d", drop_first=True).astype(float)
    for c in ["is_hol", "hol_before", "hol_after", "xmas", "s1", "c1", "s2", "c2", "s3", "c3", "t_years"]:
        L[c] = X[c]
    L["cdd"], L["cdd2"] = X["w_cdd"], X["w_cdd"] ** 2
    L["hdd"], L["hdd2"] = X["w_hdd"], X["w_hdd"] ** 2
    L["hot30"] = (X["w_pw_tmax"] - 30).clip(lower=0)
    L["cold_night"] = (10 - X["w_pw_tmin"]).clip(lower=0)
    L["hot_eve"] = (X["w_pw_teve"] - 24).clip(lower=0)
    L["buildup"] = (X["w_tmax_lag1"] - 28).clip(lower=0)
    L["summer_cdd"] = X["w_cdd"] * (X["c1"] > 0.5)
    for c in ["peak_mean_2_8", "d1_morning_mean", "peak_lag7"]:
        L[c] = X[c]
    return sm.add_constant(L, has_constant="add")


LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=20,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=900, verbose=-1, seed=7)


def fit_predict(model, Xtr, ytr, Xte, params=None):
    ok = Xtr.notna().all(axis=1) & ytr.notna()
    Xtr, ytr = Xtr[ok], ytr[ok]
    if model == "linear":
        f = sm.OLS(ytr, linear_X(Xtr)).fit()
        return f.predict(linear_X(Xte))
    p = dict(LGB_PARAMS, **(params or {}))
    n = p.pop("n_estimators")
    m = lgb.train(p, lgb.Dataset(Xtr, ytr), num_boost_round=n)
    return pd.Series(m.predict(Xte), index=Xte.index)


def augment(Xtr: pd.DataFrame, err_pool: pd.DataFrame, copies=2) -> pd.DataFrame:
    """Add season-matched, whole-day forecast-error vectors to actual-weather features."""
    out = []
    months = err_pool.index.month
    for _ in range(copies):
        Xa = Xtr.copy()
        for mth in range(1, 13):
            rows = Xa.index.month == mth
            near = np.isin(months, [(mth - 2) % 12 + 1, mth, mth % 12 + 1])
            pool = err_pool[near].values
            pick = pool[RNG.integers(0, len(pool), rows.sum())]
            Xa.loc[rows, err_pool.columns] = Xa.loc[rows, err_pool.columns].values + pick
        out.append(Xa)
    return pd.concat(out)


def rolling(model, train_src, test_src, start, end, train_from="2012-01-01", window_years=None,
            augmented=False, params=None):
    """Monthly re-fit, expanding (or fixed-length) window. Returns OOS predictions."""
    Xtr_all, Xte_all = design(train_src), design(test_src)
    if augmented:
        err = (design("fcgfs")[[c for c in Xtr_all if c.startswith("w_")]] -
               design("act")[[c for c in Xtr_all if c.startswith("w_")]]).dropna()
    preds = []
    for m0 in pd.date_range(start, end, freq="MS"):
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr_end = m0 - pd.Timedelta(days=1)          # D-1 peak unknown at 13:00 on D-1
        lo = pd.Timestamp(train_from) if window_years is None else max(pd.Timestamp(train_from),
                                                                         m0 - pd.DateOffset(years=window_years))
        tr = (df.index >= lo) & (df.index < tr_end)
        te = (df.index >= max(m0, pd.Timestamp(start))) & (df.index < m1) & (df.index <= pd.Timestamp(end))
        Xtr, ytr = Xtr_all[tr], df.loc[tr, Y]
        if augmented:
            e = err[err.index < tr_end]
            Xtr = augment(Xtr.dropna(), e)
            ytr = df.loc[Xtr.index, Y]
        Xte = Xte_all[te].dropna()
        if len(Xte) == 0:
            continue
        preds.append(fit_predict(model, Xtr, ytr, Xte, params))
    return pd.concat(preds)


# ---------------------------------------------------------------- metrics
def metrics(y, p):
    e = (p - y).dropna(); y = y.loc[e.index]
    return dict(n=len(e), MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()),
                MAPE=(e.abs() / y).mean() * 100, bias=e.mean())


def dm_test(y, p1, p2, h=7):
    """Diebold-Mariano test on absolute errors (positive stat => model 1 worse). HAC + Harvey correction."""
    i = y.index.intersection(p1.dropna().index).intersection(p2.dropna().index)
    d = (p1[i] - y[i]).abs() - (p2[i] - y[i]).abs()
    n = len(d)
    fit = sm.OLS(d.values, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": h})
    stat = fit.tvalues[0] * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return d.mean(), stat, 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))


if __name__ == "__main__":
    VAL = ("2022-01-01", "2023-12-31")
    TEST = ("2024-02-10", "2026-02-28")
    log = ["# Part B results (auto-generated by 04_forecast.py)\n"]

    # ---------------- 1. validation: choose linear window and GBM settings (oracle-free: NAIVE gfs)
    yv = df.loc[VAL[0]:VAL[1], Y]
    log.append("## Validation 2022-2023 (forecast weather = GFS)\n")
    val_rows = []
    for w in (3, 5, 8, None):
        p = rolling("linear", "act", "fcgfs", *VAL, window_years=w)
        val_rows.append(dict(model=f"linear window={w}", **metrics(yv, p)))
    grid = [dict(num_leaves=7), dict(num_leaves=15), dict(num_leaves=31),
            dict(num_leaves=15, learning_rate=0.015, n_estimators=1800), dict(num_leaves=15, min_data_in_leaf=50)]
    val_preds = []
    for g in grid:
        p = rolling("lgb", "act", "fcgfs", *VAL, params=g)
        val_preds.append(p)
        val_rows.append(dict(model=f"lgb {g}", **metrics(yv, p)))
    val = pd.DataFrame(val_rows)
    log.append(val.round(1).to_markdown(index=False) + "\n")
    lin_rows = val[val.model.str.startswith("linear")]
    best_w = [3, 5, 8, None][int(lin_rows.MAE.values.argmin())]
    best_g = grid[int(val[val.model.str.startswith("lgb")].MAE.values.argmin())]
    log.append(f"Chosen: linear window = {best_w} years; LightGBM params = {best_g}\n")
    # blend weight between our LightGBM and AEMO, chosen on VALIDATION only (no test peeking)
    pv_gbm = val_preds[grid.index(best_g)]
    av = df.loc[pv_gbm.index, "aemo_fc_peak"]
    okv = pv_gbm.notna() & av.notna()
    ws_ = np.round(np.arange(0, 1.0001, 0.05), 2)
    maes = [np.abs(w * pv_gbm[okv] + (1 - w) * av[okv] - yv.reindex(pv_gbm.index)[okv]).mean() for w in ws_]
    w_star = float(ws_[int(np.argmin(maes))])
    log.append(f"Blend weight on our LightGBM (rest on AEMO), chosen on 2022-23 validation: w = {w_star:.2f} "
               f"(validation MAE {min(maes):.1f} MW vs AEMO alone {maes[0]:.1f} MW vs LightGBM alone {maes[-1]:.1f} MW; "
               f"n = {int(okv.sum())} days)\n")
    print("\n".join(log), flush=True)

    # ---------------- 2. test period: all scenarios
    yt = df.loc[TEST[0]:TEST[1], Y]
    P = {}
    P["Seasonal naive (same day last week)"] = df.loc[yt.index, "peak_lag7"]
    P["Persistence (2 days ago)"] = df.loc[yt.index, "peak_lag2"]
    P["AEMO pre-dispatch (13:00 D-1)"] = df.loc[yt.index, "aemo_fc_peak"]
    for model, kw in (("linear", dict(window_years=best_w)), ("lgb", dict(params=best_g))):
        tag = "Linear" if model == "linear" else "LightGBM"
        P[f"{tag} | ORACLE actual weather"] = rolling(model, "act", "act", *TEST, **kw)
        for fsrc, fn in (("fcgfs", "GFS"), ("fcec", "ECMWF")):
            P[f"{tag} | NAIVE train-actual, {fn} forecast"] = rolling(model, "act", fsrc, *TEST, **kw)
        P[f"{tag} | FC-TRAINED (GFS, 2021+), ECMWF forecast"] = rolling(model, "fcgfs", "fcec", *TEST,
                                                                        train_from="2021-04-01", **kw)
        P[f"{tag} | AUGMENTED, ECMWF forecast"] = rolling(model, "act", "fcec", *TEST, augmented=True, **kw)
        P[f"{tag} | NAIVE, ECMWF STRICT timing (48h-old run)"] = rolling(model, "act", "fcec2", *TEST, **kw)
    lin_best = P["Linear | AUGMENTED, ECMWF forecast"]
    gbm_best = P["LightGBM | AUGMENTED, ECMWF forecast"]
    P["Ensemble (Linear+LightGBM, AUGMENTED, ECMWF)"] = (lin_best + gbm_best) / 2
    P["Ensemble + AEMO (equal weights)"] = (lin_best + gbm_best + 2 * P["AEMO pre-dispatch (13:00 D-1)"]) / 4
    # blend with weight fixed on validation data
    A_ = P["AEMO pre-dispatch (13:00 D-1)"]
    BL = f"BLEND LightGBM NAIVE ECMWF + AEMO (w={w_star:.2f}, set on validation)"
    BLS = f"BLEND LightGBM STRICT timing + AEMO (w={w_star:.2f}, set on validation)"
    P[BL] = w_star * P["LightGBM | NAIVE train-actual, ECMWF forecast"] + (1 - w_star) * A_
    P[BLS] = w_star * P["LightGBM | NAIVE, ECMWF STRICT timing (48h-old run)"] + (1 - w_star) * A_

    common = yt.index
    for p in P.values():
        common = common.intersection(p.dropna().index)
    yc = yt.loc[common]
    top = yc >= yc.quantile(0.9)
    hot = df.loc[common, "act_pw_tmax"] >= 32
    rows = []
    for k, p in P.items():
        r = dict(model=k, **metrics(yc, p.loc[common]))
        r["MAE_top10pct_days"] = (p.loc[common][top] - yc[top]).abs().mean()
        r["MAE_hot_days(>=32C)"] = (p.loc[common][hot] - yc[hot]).abs().mean()
        rows.append(r)
    res = pd.DataFrame(rows).sort_values("MAE")
    res.round(1).to_csv(RESULTS_DIR / "B_test_scores.csv", index=False)
    log.append(f"## Test {common.min().date()} to {common.max().date()} (n = {len(common)} days, "
               f"top-10% days n = {top.sum()}, hot days n = {hot.sum()})\n")
    log.append(res.round(1).to_markdown(index=False) + "\n")

    # ---------------- 3. significance vs AEMO and vs baseline
    log.append("## Diebold-Mariano tests (absolute error; negative mean diff => first model better)\n")
    aemo = P["AEMO pre-dispatch (13:00 D-1)"]
    for k in ["Ensemble (Linear+LightGBM, AUGMENTED, ECMWF)", "LightGBM | AUGMENTED, ECMWF forecast",
              "Linear | AUGMENTED, ECMWF forecast", "Ensemble + AEMO (equal weights)",
              "LightGBM | NAIVE train-actual, ECMWF forecast", "LightGBM | NAIVE, ECMWF STRICT timing (48h-old run)",
              BL, BLS]:
        md, st, pv = dm_test(yc, P[k], aemo)
        log.append(f"- {k} vs AEMO: mean |e| diff = {md:.1f} MW, DM = {st:.2f}, p = {pv:.3g}")
    for k in ["LightGBM | NAIVE train-actual, ECMWF forecast", "Linear | NAIVE train-actual, ECMWF forecast"]:
        k2 = k.replace("NAIVE train-actual", "AUGMENTED")
        md, st, pv = dm_test(yc, P[k2], P[k])
        log.append(f"- AUGMENTED vs NAIVE ({k.split(' |')[0]}): mean |e| diff = {md:.1f} MW, DM = {st:.2f}, p = {pv:.3g}")
    md, st, pv = dm_test(yc, P["LightGBM | ORACLE actual weather"], P["LightGBM | AUGMENTED, ECMWF forecast"])
    log.append(f"- ORACLE vs realistic (LightGBM): mean |e| diff = {md:.1f} MW, DM = {st:.2f}, p = {pv:.3g}\n")

    # ---------------- 4. prediction intervals: rolling conformal on OOS errors
    best_name = res[~res.model.str.contains("ORACLE|AEMO")].iloc[0]["model"]
    log.append(f"Best realistic stand-alone or combined model on test: **{best_name}**\n")
    pt_name = BL    # intervals are built around the final recommended forecast
    # OOS errors history: validation-period predictions with GFS (ECMWF archive not available before 2024)
    hist_gbm = rolling("lgb", "act", "fcgfs", "2022-01-01", "2024-02-09", params=best_g)
    hist = w_star * hist_gbm + (1 - w_star) * df.loc[hist_gbm.index, "aemo_fc_peak"]
    oos = pd.concat([hist, P[pt_name]]).sort_index()
    err = (oos - df.loc[oos.index, Y]).dropna()
    lo, hi = [], []
    for d in common:
        past = err[(err.index < d - pd.Timedelta(days=1)) & (err.index >= d - pd.Timedelta(days=366))]
        lo.append(past.quantile(0.10)); hi.append(past.quantile(0.90))
    band = pd.DataFrame({"pred": P[pt_name].loc[common], "lo": P[pt_name].loc[common] - np.array(hi),
                         "hi": P[pt_name].loc[common] - np.array(lo), "y": yc})
    cover = ((band.y >= band.lo) & (band.y <= band.hi)).mean()
    width = (band.hi - band.lo).mean()
    below = (band.y < band.lo).mean(); above = (band.y > band.hi).mean()
    log.append(f"## 80% prediction interval (rolling conformal, 365-day window)\n\n"
               f"- Empirical coverage {cover*100:.1f}% (target 80%); below {below*100:.1f}%, above {above*100:.1f}%; "
               f"mean width {width:.0f} MW\n")
    by_q = band.groupby(band.index.quarter).apply(lambda b: ((b.y >= b.lo) & (b.y <= b.hi)).mean() * 100)
    log.append("- Coverage by quarter (%): " + ", ".join(f"Q{q}: {v:.0f}" for q, v in by_q.items()) + "\n")
    # Variant 2 - weather-regime ('Mondrian') conformal: calibrate only on past days in the same
    # forecast-temperature regime, so that hot days get wider bands than mild days.
    fct = pd.concat([df["fcgfs_pw_tmax"].loc[:"2024-02-09"], df["fcec_pw_tmax"].loc["2024-02-10":]])
    regime = pd.cut(fct, [-99, 15, 28, 99], labels=["cold", "mild", "hot"])
    lo2, hi2 = [], []
    for d in common:
        past = err[(err.index < d - pd.Timedelta(days=1)) & (err.index >= d - pd.Timedelta(days=3 * 366))]
        same = past[regime.reindex(past.index) == regime.get(d)]
        use = same if len(same) >= 40 else past
        lo2.append(use.quantile(0.10)); hi2.append(use.quantile(0.90))
    b2 = pd.DataFrame({"lo": band.pred - np.array(hi2), "hi": band.pred - np.array(lo2), "y": yc})
    inside = lambda b: ((b.y >= b.lo) & (b.y <= b.hi))
    hotd = df.loc[common, "act_pw_tmax"] >= 32
    log.append("- Comparison of interval methods (coverage %, target 80; mean width MW):\n")
    log.append("| method | overall | Q1 (summer) | Q3 (winter) | hot days >=32C | mean width | width on hot days |")
    log.append("|---|---|---|---|---|---|---|")
    for nm, b in (("rolling 365-day conformal", band), ("weather-regime conformal", b2)):
        log.append(f"| {nm} | {inside(b).mean()*100:.1f} | {inside(b)[b.index.quarter == 1].mean()*100:.1f} | "
                   f"{inside(b)[b.index.quarter == 3].mean()*100:.1f} | {inside(b)[hotd].mean()*100:.1f} | "
                   f"{(b.hi - b.lo).mean():.0f} | {(b.hi - b.lo)[hotd].mean():.0f} |")
    log.append("")
    band["lo_regime"], band["hi_regime"] = b2.lo, b2.hi
    band.to_parquet(OUT_DIR / "test_band.parquet")
    pd.DataFrame({k: v.loc[common] for k, v in P.items()}).assign(actual=yc).to_parquet(
        OUT_DIR / "test_predictions.parquet")

    # ---------------- 5. weather-forecast error propagation
    tf = (df.loc[common, "fcec_pw_tmax"] - df.loc[common, "act_pw_tmax"])
    e_real = P["LightGBM | NAIVE train-actual, ECMWF forecast"].loc[common] - yc
    e_orac = P["LightGBM | ORACLE actual weather"].loc[common] - yc
    gfs_t = (df.loc[common, "fcgfs_pw_tmax"] - df.loc[common, "act_pw_tmax"])
    log.append("## Weather forecast quality (population-weighted daily max temperature, test period)\n")
    log.append(f"- ECMWF day-ahead: MAE {tf.abs().mean():.2f} °C, bias {tf.mean():+.2f} °C; "
               f"GFS: MAE {gfs_t.abs().mean():.2f} °C, bias {gfs_t.mean():+.2f} °C")
    sl = sm.OLS((e_real - e_orac).values, sm.add_constant(tf.values)).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    log.append(f"- Extra demand error caused by temperature-forecast error: {sl.params[1]:.0f} MW per °C "
               f"(95% CI {sl.conf_int()[1][0]:.0f} to {sl.conf_int()[1][1]:.0f})\n")
    s_hot = tf[df.loc[common, "act_pw_tmax"] >= 32]
    log.append(f"- On hot days (actual ≥32 °C) the ECMWF forecast bias is {s_hot.mean():+.2f} °C "
               f"(n = {len(s_hot)}) - forecasts tend to under-predict the extremes.\n")

    with open(RESULTS_DIR / "B_forecast_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("\n".join(log))

    # ---------------- figures
    order = res.set_index("model")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    names = list(order.index)
    colors = ["#41ab5d" if n.startswith("BLEND") else "#d94801" if "AEMO" in n else "#999" if ("naive" in n.lower() and "|" not in n) or "Persistence" in n
              else "#c6dbef" if "ORACLE" in n else "#2171b5" for n in names]
    ax.barh(names[::-1], order["MAE"].values[::-1], color=colors[::-1])
    for i, v in enumerate(order["MAE"].values[::-1]):
        ax.text(v + 5, i, f"{v:.0f}", va="center", fontsize=8)
    ax.set_xlabel("Mean absolute error of daily peak forecast (MW), test 2024-02 to 2026-02")
    ax.set_title("Day-ahead NSW peak demand forecasts: who is most accurate?\n"
                 "(light blue = ORACLE: uses weather that would not be known in advance)", fontsize=10)
    ax.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout(); fig.savefig(FIG_DIR / "B1_test_accuracy.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    labs = ["ORACLE\n(actual wx)", "NAIVE\n(ECMWF)", "STRICT\ntiming", "NAIVE\n(GFS)", "FC-TRAINED\n(ECMWF)",
            "AUGMENTED\n(ECMWF)"]
    keys = ["ORACLE actual weather", "NAIVE train-actual, ECMWF forecast", "NAIVE, ECMWF STRICT timing (48h-old run)",
            "NAIVE train-actual, GFS forecast", "FC-TRAINED (GFS, 2021+), ECMWF forecast", "AUGMENTED, ECMWF forecast"]
    x = np.arange(len(labs))
    for j, (tag, c) in enumerate((("Linear", "#6baed6"), ("LightGBM", "#08519c"))):
        v = [order.loc[f"{tag} | {k}", "MAE"] for k in keys]
        ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=c, label=tag)
    ax.axhline(order.loc["AEMO pre-dispatch (13:00 D-1)", "MAE"], color="#d94801", ls="--", label="AEMO")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("MAE (MW)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("The leakage gap: accuracy with actual vs forecast weather", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_DIR / "B2_leakage_gap.png"); plt.close(fig)

    # heatwave window: the hottest test day +- 10 days
    d0 = df.loc[common, "act_pw_tmax"].idxmax()
    w = band.loc[d0 - pd.Timedelta(days=12): d0 + pd.Timedelta(days=12)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(w.index, w.lo / 1000, w.hi / 1000, color="#9ecae1", alpha=0.5, label="80% interval")
    ax.plot(w.index, w.y / 1000, "k-o", ms=3, label="Actual peak")
    ax.plot(w.index, w.pred / 1000, color="#08519c", lw=2, label="Blend forecast (ours + AEMO)")
    ax.plot(w.index, P["AEMO pre-dispatch (13:00 D-1)"].loc[w.index] / 1000, color="#d94801", ls="--", label="AEMO")
    ax.set_ylabel("Daily peak (GW)"); ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.set_title(f"Forecasts around the hottest test-period day ({d0.date()})", fontsize=10)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG_DIR / "B3_heatwave_window.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(tf, (e_real - e_orac), s=6, alpha=0.4, color="#08519c")
    xs = np.linspace(tf.min(), tf.max(), 10)
    ax.plot(xs, sl.params[0] + sl.params[1] * xs, color="#d94801")
    ax.set_xlabel("Error in forecast of pop-weighted Tmax (°C)")
    ax.set_ylabel("Extra demand-forecast error vs oracle (MW)")
    ax.set_title(f"Temperature-forecast errors propagate: ~{sl.params[1]:.0f} MW per °C", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_DIR / "B4_error_propagation.png"); plt.close(fig)
