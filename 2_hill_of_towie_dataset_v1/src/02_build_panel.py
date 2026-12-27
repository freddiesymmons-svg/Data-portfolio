"""Build one clean 10-minute panel for all 21 turbines, cut at 1 September 2024 (DATA_END).

Steps
1. Load the Parquet extracts; convert end-of-period timestamps to start-of-period.
2. Decide, for every turbine and 10 minutes, whether it was in NORMAL OPERATION:
     running the whole period, no stop flags, no power set-point reduction,
     pitch and generator speed in their normal ranges, no operator-logged
     downtime (RES ShutdownDuration file, to Aug 2024), no icing alarm, and
     ambient temperature >= 2 C (icing can reduce output without an alarm).
3. Calibrate each nacelle's compass ('northing') against ERA5 reanalysis wind
   direction, week by week, so wind direction is comparable between turbines
   and over time. Our weekly estimates are checked against the corrections RES
   published for 2016-2023 (results/northing_check.md).
4. Build a farm 'consensus' wind direction from the calibrated nacelles.
"""
import glob
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from config import DATA_END, ERA5_DIR, META_DIR, PQ_DIR, RESULTS_DIR, STATION_OFFSET, TURBINES

ICING_CODES = {102, 8210, 8230, 8234, 8235, 8236}


def load_scada() -> pd.DataFrame:
    files = sorted(glob.glob(str(PQ_DIR / "scada_*.parquet")))
    # v1.0.0 vintage: only monthly files up to Sep 2024 are read (the Sep file holds the interval
    # ending 1 Sep 00:00, i.e. the last 10 minutes of August); everything later is never touched.
    files = [f for f in files if Path(f).stem <= "scada_2024_09"]
    cols = {"wtc_ActPower_mean": "power", "wtc_AcWindSp_mean": "ws", "wtc_AcWindSp_stddev": "ws_sd",
            "wtc_NacelPos_mean": "nacelle", "wtc_PitcPosA_mean": "pitch", "wtc_GenRpm_mean": "rpm",
            "wtc_AmbieTmp_mean": "temp", "wtc_PowerRef_endvalue": "pref", "wtc_ScInOper_timeon": "t_run",
            "wtc_ScReToOp_timeon": "t_ready", "wtc_ScTurSto_timeon": "t_err", "wtc_ScEnvSto_timeon": "t_env",
            "wtc_ScGrdSto_timeon": "t_grd", "wtc_ScComSto_timeon": "t_com", "wtc_PowerRed_timeon": "t_pred"}
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        d = d[[c for c in ["TimeStamp", "StationId", *cols] if c in d.columns]].rename(columns=cols)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = df.pop("TimeStamp") - pd.Timedelta(minutes=10)
    df["turbine"] = "T" + (df.pop("StationId") - STATION_OFFSET).astype(int).astype(str).str.zfill(2)
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    df = df[df.ts < pd.Timestamp(DATA_END)]
    return df.drop_duplicates(["ts", "turbine"]).sort_values(["turbine", "ts"]).reset_index(drop=True)


def shutdown_flags() -> pd.DataFrame:
    with zipfile.ZipFile(META_DIR / "Hill_of_Towie_ShutdownDuration.zip") as zf:
        s = pd.read_csv(zf.open("ShutdownDuration.csv"))
    s["ts"] = pd.to_datetime(s["TimeStamp_StartFormat"]).dt.tz_localize(None)
    return s.rename(columns={"TurbineName": "turbine", "ShutdownDuration": "shutdown_s"})[["ts", "turbine", "shutdown_s"]]


def icing_flags(index: pd.DataFrame) -> pd.Series:
    files = sorted(glob.glob(str(PQ_DIR / "alarms_*.parquet")))
    al = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    al["Alarmcode"] = pd.to_numeric(al["Alarmcode"], errors="coerce")
    al = al[al["Alarmcode"].isin(ICING_CODES)].copy()
    al["on"] = pd.to_datetime(al["TimeOn"], errors="coerce")
    al["off"] = pd.to_datetime(al["TimeOff"], errors="coerce").fillna(al["on"] + pd.Timedelta(hours=6))
    al["turbine"] = "T" + (pd.to_numeric(al["StationNr"]) - STATION_OFFSET).astype(int).astype(str).str.zfill(2)
    flag = pd.Series(False, index=index.index)
    for t, g in al.groupby("turbine"):
        rows = index["turbine"] == t
        ts = index.loc[rows, "ts"].values
        hit = np.zeros(len(ts), bool)
        starts = (g["on"].dt.floor("10min") - pd.Timedelta(minutes=10)).values
        ends = g["off"].dt.ceil("10min").values
        order = np.argsort(starts)
        for a, b in zip(starts[order], ends[order]):
            i0, i1 = np.searchsorted(ts, a), np.searchsorted(ts, b)
            hit[i0:i1] = True
        flag[rows] = hit
    return flag


def circ_mean_deg(a):
    a = np.deg2rad(a)
    return np.rad2deg(np.arctan2(np.nanmean(np.sin(a)), np.nanmean(np.cos(a)))) % 360


def wrap180(x):
    return (x + 180) % 360 - 180


if __name__ == "__main__":
    df = load_scada()
    print("loaded", df.shape, df.ts.min(), df.ts.max(), flush=True)
    sd = shutdown_flags()
    df = df.merge(sd, on=["ts", "turbine"], how="left")
    df["icing"] = icing_flags(df[["ts", "turbine"]])
    base = ((df.t_run >= 600) & (df.t_ready >= 600) & (df.t_err == 0) & (df.t_env == 0) &
            (df.t_grd == 0) & (df.t_com == 0) & df.pitch.between(-10, 40) & df.rpm.between(500, 1600) &
            (df.shutdown_s.fillna(0) == 0) & (~df.icing) & (df.temp >= 2) & df.power.notna() & df.ws.notna())
    unlimited = (df.pref >= 2299) & (df.t_pred.fillna(0) == 0)
    # strict: used for the TEST turbine (no power limit of any kind)
    df["normal"] = base & unlimited
    # relaxed: used for REFERENCE turbines. T16/T17 often run under stepped sector-management
    # limits (1990/2120/2210 kW); a limit that is not binding (power well below it) does not
    # change the turbine's behaviour, so those periods remain valid as reference information.
    df["normal_ref"] = base & (unlimited | (df.power < df.pref - 200))

    # ---------------- northing vs ERA5 (hourly, interpolated with sin/cos)
    era = pd.read_parquet(ERA5_DIR / "era5_hot_hourly.parquet").set_index("time")
    r = np.deg2rad(era["wind_direction_100m"])
    e10 = pd.DataFrame({"s": np.sin(r), "c": np.cos(r), "era_ws": era["wind_speed_100m"],
                        "era_temp": era["temperature_2m"], "era_p": era["surface_pressure"]})
    e10 = e10.resample("10min").interpolate(limit=6)
    e10["era_dir"] = np.rad2deg(np.arctan2(e10.s, e10.c)) % 360
    df = df.merge(e10[["era_dir", "era_ws", "era_temp", "era_p"]], left_on="ts", right_index=True, how="left")
    ok = df.normal & (df.ws > 5) & df.era_dir.notna()
    df["week"] = df.ts.dt.to_period("W").dt.start_time
    wk = (df[ok].assign(d=wrap180(df.loc[ok, "nacelle"] - df.loc[ok, "era_dir"]))
          .groupby(["turbine", "week"])["d"].agg(lambda x: wrap180(circ_mean_deg(x)))
          .rename("offset").reset_index())
    # robust smoothing: 3-week rolling circular median-ish (median of wrapped values around a local centre)
    wk["offset_s"] = wk.groupby("turbine")["offset"].transform(
        lambda x: x.rolling(3, center=True, min_periods=1).median())
    df = df.merge(wk[["turbine", "week", "offset_s"]], on=["turbine", "week"], how="left")
    df["offset_s"] = df.groupby("turbine")["offset_s"].transform(lambda x: x.ffill().bfill())
    df["dir"] = (df["nacelle"] - df["offset_s"]) % 360          # calibrated to ERA5 north

    # consensus farm direction (circular mean of calibrated nacelles of normally operating turbines)
    rr = np.deg2rad(df["dir"].where(df.normal))
    cons = pd.DataFrame({"ts": df.ts, "s": np.sin(rr), "c": np.cos(rr)}).groupby("ts")[["s", "c"]].mean()
    cons["farm_dir"] = np.rad2deg(np.arctan2(cons.s, cons.c)) % 360
    df = df.merge(cons[["farm_dir"]], left_on="ts", right_index=True, how="left")

    keep = ["ts", "turbine", "power", "ws", "ws_sd", "nacelle", "dir", "pitch", "rpm", "temp", "pref",
            "normal", "normal_ref", "icing", "shutdown_s", "era_dir", "era_ws", "era_temp", "era_p", "farm_dir"]
    df[keep].to_parquet(PQ_DIR / "panel_v1.parquet", index=False)
    wk.to_parquet(PQ_DIR / "northing_weekly_v1.parquet", index=False)

    # ---------------- check our northing against RES published corrections
    import yaml  # noqa: E402
    from config import DATA_ROOT  # noqa: E402
    # RES's public repo (github.com/resgroup/hill-of-towie-open-source-analysis), cloned next to the data
    res_yaml = (DATA_ROOT.parent / "res-code" / "scripts" / "uplift_analysis_2025" / "wind_up_config"
                / "northing" / "optimized_northing_corrections.yaml")
    rows = yaml.safe_load(open(res_yaml))
    res = pd.DataFrame(rows, columns=["turbine", "from", "corr"])
    res["from"] = pd.to_datetime(res["from"])
    cmp = []
    for t, g in wk.groupby("turbine"):
        rg = res[res.turbine == t].sort_values("from")
        idx = np.searchsorted(rg["from"].values, g["week"].values, side="right") - 1
        valid = idx >= 0
        gg = g[valid].copy()
        gg["res_corr"] = rg["corr"].values[idx[valid]]
        gg = gg[gg.week < "2024-01-01"]
        # RES: true = nacelle + corr  -> our offset (nacelle - true) should equal -corr (up to a common ERA5 bias)
        gg["diff"] = wrap180(gg["offset_s"] + gg["res_corr"])
        cmp.append(gg)
    cmp = pd.concat(cmp)
    common_bias = wrap180(circ_mean_deg(cmp["diff"].dropna()))
    cmp["diff_db"] = wrap180(cmp["diff"] - common_bias)
    summ = cmp.groupby("turbine")["diff_db"].agg(median_abs=lambda x: x.abs().median(),
                                                 p90_abs=lambda x: x.abs().quantile(0.9), n_weeks="count")
    with open(RESULTS_DIR / "northing_check.md", "w", encoding="utf-8") as f:
        f.write("# Northing calibration check (ours vs RES published corrections, 2019-2023)\n\n")
        f.write(f"Common offset between ERA5-north and RES-north: {common_bias:.1f} deg "
                f"(expected: ERA5 direction at 100 m vs hub height, plus reanalysis bias).\n\n")
        f.write("After removing that common offset, weekly disagreement per turbine (deg):\n\n")
        f.write(summ.round(1).to_markdown() + "\n\n")
        f.write(f"Overall median |disagreement| = {cmp['diff_db'].abs().median():.1f} deg; "
                f"90th percentile = {cmp['diff_db'].abs().quantile(0.9):.1f} deg\n")
    print(open(RESULTS_DIR / "northing_check.md", encoding="utf-8").read())
    print(df.groupby(df.ts.dt.year)["normal"].mean())
