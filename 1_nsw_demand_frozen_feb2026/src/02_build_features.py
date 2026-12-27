"""Turn raw demand, weather and AEMO forecasts into one daily modelling table.

THE FORECASTING SET-UP (this defines what 'no leakage' means here)
-----------------------------------------------------------------
We forecast the peak half-hourly demand of day D, standing at 13:00 market
time on day D-1 (roughly when AEMO publishes its day-ahead pre-dispatch run).
At that moment we know:
  * demand up to the end of day D-2 (D-1 is only half over)   -> demand lags >= 2
  * weather FORECASTS for D-1 and D                           -> fc_* columns
  * observed weather up to D-2                                -> act_* lagged
We do NOT know the actual weather of D. Columns prefixed act_ for day D are
kept only for the 'oracle' experiment that measures how much a model is
flattered when it is (wrongly) given the actual weather.

All dates are AEMO market dates (AEST = UTC+10, no daylight saving).
"""
import numpy as np
import pandas as pd
import holidays

from config import DATA_END, MMSDM_DIR, PROCESSED_DIR, SITES, WEATHER_DIR

W = pd.Series({k: v[2] for k, v in SITES.items()})
W = W / W.sum()                      # population weights, sum to 1


def daily_weather(hourly: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Aggregate hourly weather (UTC) to market days, per site."""
    h = hourly.copy()
    h["mt"] = h["time"] + pd.Timedelta(hours=10)          # UTC -> AEST market time
    h["date"] = h["mt"].dt.normalize()
    h["hr"] = h["mt"].dt.hour
    t, at = f"temperature_2m{suffix}", f"apparent_temperature{suffix}"
    rh, sw, cc = f"relative_humidity_2m{suffix}", f"shortwave_radiation{suffix}", f"cloud_cover{suffix}"
    g = h.groupby(["site", "date"])
    out = pd.DataFrame({
        "tmax": g[t].max(), "tmin": g[t].min(), "tmean": g[t].mean(),
        "atmax": g[at].max().where(g[at].count() >= 20),
        "rh": g[rh].mean().where(g[rh].count() >= 20),
        "rad": g[sw].sum(min_count=20) * 3600 / 1e6,         # MJ/m2/day; NaN unless (almost) complete
        "cloud": h[(h.hr >= 9) & (h.hr <= 16)].groupby(["site", "date"])[cc].mean()
                 .where(h[(h.hr >= 9) & (h.hr <= 16)].groupby(["site", "date"])[cc].count() >= 7),
        "teve": h[(h.hr >= 17) & (h.hr <= 20)].groupby(["site", "date"])[t].mean(),
        "n": g[t].count(),
    })
    out = out[out["n"] >= 20].drop(columns="n")             # need (almost) a full day
    return out


def pop_weighted(per_site: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Population-weighted state index + a few individually useful sites."""
    wide = per_site.unstack("site")
    res = {}
    for var in per_site.columns:
        m = wide[var]
        ok = m.notna().all(axis=1)
        res[f"{prefix}pw_{var}"] = (m[ok] * W[m.columns]).sum(axis=1)
    df = pd.DataFrame(res)
    # degree days on the population-weighted daily mean temperature
    df[f"{prefix}cdd"] = (df[f"{prefix}pw_tmean"] - 21).clip(lower=0)
    df[f"{prefix}hdd"] = (16 - df[f"{prefix}pw_tmean"]).clip(lower=0)
    for s in SITES:                                          # per-site max/min for learned weights & GBM
        df[f"{prefix}{s}_tmax"] = wide["tmax"][s]
        df[f"{prefix}{s}_tmin"] = wide["tmin"][s]
    return df


def aemo_day_ahead() -> pd.Series:
    """AEMO pre-dispatch forecast of daily peak, from the last run published by 13:00 on D-1."""
    files = sorted(MMSDM_DIR.glob("predispatch_nsw_*.parquet"))
    pdx = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    pdx["date"] = (pdx["DATETIME"] - pd.Timedelta(seconds=1)).dt.normalize()
    pdx["cutoff"] = pdx["date"] - pd.Timedelta(days=1) + pd.Timedelta(hours=13)
    pdx = pdx[pdx["LASTCHANGED"] <= pdx["cutoff"]]
    # latest qualifying run for each target day
    last = pdx.groupby("date")["LASTCHANGED"].transform("max")
    pdx = pdx[pdx["LASTCHANGED"] == last]
    g = pdx.groupby("date")
    s = g["TOTALDEMAND"].max().where(g["TOTALDEMAND"].count() >= 48)
    s.name = "aemo_fc_peak"
    run_time = g["LASTCHANGED"].first()
    print("AEMO day-ahead runs: median publication time on D-1 =",
          (run_time - run_time.index + pd.Timedelta(days=1)).median())
    return s


def calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    hol = holidays.Australia(subdiv="NSW", years=range(idx.year.min(), idx.year.max() + 2))
    d = pd.DataFrame(index=idx)
    d["dow"] = idx.dayofweek
    d["is_hol"] = [x.date() in hol for x in idx]
    d["hol_before"] = [(x + pd.Timedelta(days=1)).date() in hol for x in idx]
    d["hol_after"] = [(x - pd.Timedelta(days=1)).date() in hol for x in idx]
    d["xmas"] = ((idx.month == 12) & (idx.day >= 24)) | ((idx.month == 1) & (idx.day <= 4))
    doy = idx.dayofyear / 365.25
    for k in (1, 2, 3):
        d[f"s{k}"] = np.sin(2 * np.pi * k * doy)
        d[f"c{k}"] = np.cos(2 * np.pi * k * doy)
    d["t_years"] = (idx - pd.Timestamp("2010-01-01")).days / 365.25
    return d.astype(float)


if __name__ == "__main__":
    daily = pd.read_parquet(PROCESSED_DIR / "demand_daily.parquet")
    act = pd.read_parquet(WEATHER_DIR / "actual_hourly.parquet")
    act_d = pop_weighted(daily_weather(act), "act_")

    tables = [daily, act_d]
    for model in ("gfs_seamless", "ecmwf_ifs025"):
        f = WEATHER_DIR / f"forecast_{model}_hourly.parquet"
        fc = pd.read_parquet(f)
        tag = "gfs" if model.startswith("gfs") else "ec"
        fc_d = pop_weighted(daily_weather(fc, "_previous_day1"), f"fc{tag}_")
        tables.append(fc_d)
        # STRICT-TIMING version: Open-Meteo's _previous_day1 is the value 'predicted 24 h before
        # valid time', so for afternoon hours of D it comes from a run published ~15-17h AEST on
        # D-1, slightly AFTER our 13:00 cut-off. _previous_day2 (48 h before) was certainly
        # available. Temperature-only features from day-2 runs give a strictly honest lower bound.
        fc2 = fc[["site", "time", "temperature_2m_previous_day2"]].rename(
            columns={"temperature_2m_previous_day2": "temperature_2m"})
        for v in ("apparent_temperature", "relative_humidity_2m", "shortwave_radiation", "cloud_cover"):
            fc2[v] = np.nan
        fc2_d = pop_weighted(daily_weather(fc2), f"fc{tag}2_")
        tables.append(fc2_d[[c for c in fc2_d.columns if not c.endswith(("atmax", "rh", "rad", "cloud"))]])

    df = pd.concat(tables, axis=1).sort_index()
    df = df.join(aemo_day_ahead(), how="left")
    df = df.join(calendar(df.index))

    # demand history known at 13:00 on D-1
    for k in (2, 3, 7, 14, 364):
        df[f"peak_lag{k}"] = df["peak_mw"].shift(k)
    df["peak_mean_2_8"] = df["peak_mw"].shift(2).rolling(7).mean()
    df["energy_mean_2_8"] = df["energy_gwh"].shift(2).rolling(7).mean()
    df["midday_mean_2_8"] = df["midday_mw"].shift(2).rolling(7).mean()
    # D-1 morning demand (intervals ending 00:30..12:30) IS public by 13:00 on D-1
    hh = pd.read_parquet(PROCESSED_DIR / "demand_halfhourly.parquet")
    st = hh.index - pd.Timedelta(seconds=1)
    morning = hh[(st.hour < 12) | ((st.hour == 12) & (st.minute < 30))]
    mdate = (morning.index - pd.Timedelta(seconds=1)).normalize()
    m = morning.groupby(mdate)["demand_mw"].agg(["mean", "max"])
    df["d1_morning_mean"] = m["mean"].reindex(df.index).shift(1)
    df["d1_morning_max"] = m["max"].reindex(df.index).shift(1)
    # observed weather known by then (D-2), and 'heat build-up'
    df["act_pw_tmax_lag2"] = df["act_pw_tmax"].shift(2)
    for tag in ("gfs", "ec"):
        df[f"fc{tag}_pw_tmax_lag1"] = df[f"fc{tag}_pw_tmax"].shift(1)   # forecast for D-1, known at D-1 13:00
    df["act_pw_tmax_lag1"] = df["act_pw_tmax"].shift(1)                  # oracle-only
    df["fcec2_pw_tmax_lag1"] = df["fcec_pw_tmax"].shift(1)   # D-1 afternoon run from D-2 is available at 13:00 D-1
    df["fcgfs2_pw_tmax_lag1"] = df["fcgfs_pw_tmax"].shift(1)
    df = df[(df.index >= "2010-01-08") & (df.index < DATA_END)].copy()
    df.to_parquet(PROCESSED_DIR / "features_daily.parquet")
    print(df.shape)
    print(df[["peak_mw", "act_pw_tmax", "fcgfs_pw_tmax", "fcec_pw_tmax", "aemo_fc_peak"]].describe().T)
