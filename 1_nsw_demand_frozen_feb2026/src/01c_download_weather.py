"""Download hourly weather for the demand-weighted NSW/ACT sites from Open-Meteo.

Two very different kinds of weather data are downloaded, and the difference
is the heart of the project's leakage test:

1. ACTUALS ("what the weather turned out to be") - Open-Meteo Historical
   Weather API (ERA5/ERA5-Land reanalysis), 2010 onwards.
2. DAY-AHEAD FORECASTS ("what forecasters believed the day before") -
   Open-Meteo Previous Runs API, `*_previous_day1` variables, i.e. the value
   predicted by the model run issued one day earlier.
   gfs_seamless: from 2021-03; ecmwf_ifs025: from 2024-02.

A real day-ahead demand forecast can only ever use (2). Training and testing
with (1) quietly gives the model tomorrow's weather - a form of leakage.
"""
import time

import pandas as pd
import requests

from config import SITES, WEATHER_DIR

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
PREV = "https://previous-runs-api.open-meteo.com/v1/forecast"
TZ = "GMT"  # download in UTC; converted to AEMO market time (UTC+10, no DST) later

ACT_VARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m",
            "shortwave_radiation", "cloud_cover"]
FC_BASE = ["temperature_2m", "apparent_temperature", "relative_humidity_2m",
           "shortwave_radiation", "cloud_cover"]
FC_VARS = [f"{v}_previous_day1" for v in FC_BASE] + ["temperature_2m_previous_day2"]


def get(url, params, tries=30):
    """GET with patience: the free API has an hourly quota (long requests count
    as many calls), so on HTTP 429 we wait in 5-minute steps for up to ~2.5 h."""
    for k in range(tries):
        r = requests.get(url, params=params, timeout=300)
        if r.status_code == 200:
            return r.json()
        wait = 300 if r.status_code == 429 else 30 * (k + 1)
        print(f"  HTTP {r.status_code}: {r.text[:120]} -> retry in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"failed {url} {params}")


def to_frame(j, site):
    df = pd.DataFrame(j["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df.insert(0, "site", site)
    return df


def cached_site(kind, site, fetch):
    """Download one site once; keep a per-site file so an interruption loses nothing."""
    part = WEATHER_DIR / "parts" / f"{kind}_{site}.parquet"
    part.parent.mkdir(exist_ok=True)
    if not part.exists():
        print(kind, site, flush=True)
        to_frame(fetch(), site).to_parquet(part, index=False)
        time.sleep(10)  # be polite to the free API
    return pd.read_parquet(part)


# Downloads stop at 28 Feb 2026, and the cut-off is applied again when data are loaded
# (DATA_END in config.py).
def download_actuals(start="2010-01-01", end="2026-02-28"):
    out = WEATHER_DIR / "actual_hourly.parquet"
    if out.exists():
        print("actuals cached"); return
    frames = [cached_site("actual", site, lambda lat=lat, lon=lon: get(ARCHIVE, dict(
        latitude=lat, longitude=lon, start_date=start, end_date=end,
        hourly=",".join(ACT_VARS), timezone=TZ))) for site, (lat, lon, _) in SITES.items()]
    pd.concat(frames).to_parquet(out, index=False)


def download_forecasts(model, start, end="2026-02-28"):
    out = WEATHER_DIR / f"forecast_{model}_hourly.parquet"
    if out.exists():
        print(model, "cached"); return
    frames = [cached_site(f"fc_{model}", site, lambda lat=lat, lon=lon: get(PREV, dict(
        latitude=lat, longitude=lon, start_date=start, end_date=end,
        hourly=",".join(FC_VARS), timezone=TZ, models=model))) for site, (lat, lon, _) in SITES.items()]
    pd.concat(frames).to_parquet(out, index=False)


if __name__ == "__main__":
    download_actuals()
    download_forecasts("gfs_seamless", "2021-03-20")
    download_forecasts("ecmwf_ifs025", "2024-02-01")
    print("done")
