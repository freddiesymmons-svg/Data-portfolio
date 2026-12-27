"""Build a clean, consistent half-hourly and daily NSW demand dataset.

Data: AEMO 'Aggregated price and demand data', region NSW1 (NSW + ACT),
TOTALDEMAND in MW. Timestamps are the END of each interval, in market time
(AEST, UTC+10, no daylight saving).

Data-quality decisions (each one matters for the results):
* AEMO moved from 30-minute to 5-minute settlement on 1 Oct 2021. A daily
  maximum of 5-minute values is systematically higher than a maximum of
  30-minute averages (short spikes are not averaged out), which would create
  a fake upward jump in 'peak demand' in Oct 2021. All data is therefore
  harmonised to 30-minute averages before any daily statistic is taken.
* Days with incomplete data are flagged and excluded from modelling.
"""
import glob

import numpy as np
import pandas as pd

from config import AEMO_DIR, DATA_END, PROCESSED_DIR, RESULTS_DIR


def load_raw() -> pd.DataFrame:
    files = sorted(glob.glob(str(AEMO_DIR / "PRICE_AND_DEMAND_*_NSW1.csv")))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df["end"] = pd.to_datetime(df["SETTLEMENTDATE"], format="mixed")
    df = df.drop_duplicates("end").sort_values("end")
    return df[["end", "TOTALDEMAND", "RRP"]]


def to_half_hourly(df: pd.DataFrame) -> pd.DataFrame:
    # Label every interval by the end of the half-hour it falls in.
    # 5-min interval ending 12:05 belongs to the half-hour ending 12:30.
    hh_end = (df["end"] - pd.Timedelta(seconds=1)).dt.floor("30min") + pd.Timedelta("30min")
    g = df.groupby(hh_end)
    hh = pd.DataFrame({"demand_mw": g["TOTALDEMAND"].mean(),
                       "price": g["RRP"].mean(),
                       "n_obs": g.size()})
    hh.index.name = "end"
    # completeness: 1 obs per half hour before Oct-2021, 6 after
    expected = np.where(hh.index < pd.Timestamp("2021-10-01 00:05"), 1, 6)
    hh["complete"] = hh["n_obs"] >= expected
    return hh


def to_daily(hh: pd.DataFrame) -> pd.DataFrame:
    hh = hh.copy()
    hh["date"] = (hh.index - pd.Timedelta(seconds=1)).normalize()  # calendar day of interval
    hh["hour"] = (hh.index - pd.Timedelta("15min")).hour + (hh.index - pd.Timedelta("15min")).minute / 60
    g = hh.groupby("date")
    daily = pd.DataFrame({
        "peak_mw": g["demand_mw"].max(),
        "mean_mw": g["demand_mw"].mean(),
        "min_mw": g["demand_mw"].min(),
        "n_hh": g.size(),
        "n_complete": g["complete"].sum(),
    })
    idx = g["demand_mw"].idxmax()
    daily["peak_hour"] = hh.loc[idx.values, "hour"].values
    midday = hh[(hh["hour"] >= 11) & (hh["hour"] <= 14)].groupby("date")["demand_mw"].mean()
    daily["midday_mw"] = midday
    evening = hh[(hh["hour"] >= 17) & (hh["hour"] <= 20)].groupby("date")["demand_mw"].mean()
    daily["evening_mw"] = evening
    daily["energy_gwh"] = daily["mean_mw"] * 24 / 1000
    daily["valid"] = (daily["n_hh"] == 48) & (daily["n_complete"] == 48)
    return daily


if __name__ == "__main__":
    raw = load_raw()
    raw = raw[raw["end"] <= pd.Timestamp(DATA_END)]   # interval ending 00:00 on 1 Mar belongs to 28 Feb
    hh = to_half_hourly(raw)
    daily = to_daily(hh)
    # The 5-min vs 30-min artefact, quantified on the 5-minute era:
    five = raw[raw["end"] >= "2021-10-01 00:05"].copy()
    five["date"] = (five["end"] - pd.Timedelta(seconds=1)).dt.normalize()
    max5 = five.groupby("date")["TOTALDEMAND"].max()
    max30 = daily.loc[max5.index, "peak_mw"]
    diff = (max5 - max30).describe()
    hh.to_parquet(PROCESSED_DIR / "demand_halfhourly.parquet")
    daily.to_parquet(PROCESSED_DIR / "demand_daily.parquet")
    with open(RESULTS_DIR / "data_quality_demand.md", "w") as f:
        f.write("# Demand data quality log\n\n")
        f.write(f"- Raw rows: {len(raw):,}; first interval end {raw['end'].min()}, last {raw['end'].max()}\n")
        f.write(f"- Half-hours: {len(hh):,}; incomplete half-hours: {(~hh['complete']).sum():,}\n")
        f.write(f"- Days: {len(daily):,}; days failing completeness check: {(~daily['valid']).sum():,}\n")
        bad = daily.index[~daily["valid"]]
        f.write(f"- Invalid days: {', '.join(str(d.date()) for d in bad[:30])}{' ...' if len(bad) > 30 else ''}\n")
        f.write("\n## Settlement-interval artefact (Oct 2021 onwards)\n\n")
        f.write("Daily max of raw 5-minute demand minus daily max of 30-minute averages (MW):\n\n")
        f.write(f"- mean {diff['mean']:.1f}, median {diff['50%']:.1f}, 90th pct {max5.sub(max30).quantile(0.9):.1f}, max {diff['max']:.1f}\n")
        f.write("- Using raw 5-minute peaks would therefore inflate post-2021 peaks by this amount on average; "
                "all analysis uses 30-minute averages.\n")
    print(open(RESULTS_DIR / "data_quality_demand.md").read())
    print(daily.tail())
