"""Download AEMO's own archived pre-dispatch demand forecasts for NSW.

Why: the strongest benchmark for a demand forecast is the system operator's
own forecast, issued at the same time of day with the information it had then.

Source: AEMO MMSDM archive, PREDISP_ALL_DATA/PREDISPATCHREGIONSUM (all runs).
Each monthly zip holds every 30-minute pre-dispatch run for all regions.
We keep only NSW1, non-intervention rows, and a few columns, then delete the zip.
"""
import io
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import MMSDM_DIR

BASE = "https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM"
UA = {"User-Agent": "Mozilla/5.0 (research download)"}
KEEP = ["PREDISPATCHSEQNO", "RUNNO", "REGIONID", "PERIODID", "INTERVENTION",
        "TOTALDEMAND", "DATETIME", "LASTCHANGED"]


def month_file_url(y: int, m: int) -> str | None:
    d = f"{BASE}/{y}/MMSDM_{y}_{m:02d}/MMSDM_Historical_Data_SQLLoader/PREDISP_ALL_DATA/"
    r = requests.get(d, headers=UA, timeout=60)
    if r.status_code != 200:
        return None
    hrefs = re.findall(r'HREF="([^"]+)"', r.text, flags=re.I)
    hits = [h for h in hrefs if "PREDISPATCHREGIONSUM" in h.upper()]
    if not hits:
        return None
    return "https://nemweb.com.au" + hits[0]


def fetch_month(ym):
    y, m = ym
    out = MMSDM_DIR / f"predispatch_nsw_{y}{m:02d}.parquet"
    if out.exists():
        return f"{y}-{m:02d} cached"
    url = month_file_url(y, m)
    if url is None:
        return f"{y}-{m:02d} NOT FOUND"
    raw = requests.get(url, headers=UA, timeout=600).content
    zf = zipfile.ZipFile(io.BytesIO(raw))
    name = [n for n in zf.namelist() if n.upper().endswith(".CSV")][0]
    parts = []
    with zf.open(name) as fh:
        reader = pd.read_csv(fh, skiprows=1, chunksize=500_000, low_memory=False,
                             usecols=lambda c: c in KEEP or c == "I")
        for ch in reader:
            ch = ch[(ch["I"] == "D") & (ch["REGIONID"] == "NSW1")]
            ch = ch[pd.to_numeric(ch["INTERVENTION"], errors="coerce") == 0]
            parts.append(ch[KEEP])
    df = pd.concat(parts, ignore_index=True)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"])
    df["LASTCHANGED"] = pd.to_datetime(df["LASTCHANGED"])
    df["TOTALDEMAND"] = pd.to_numeric(df["TOTALDEMAND"], errors="coerce")
    df.drop(columns=["REGIONID", "INTERVENTION"]).to_parquet(out, index=False)
    return f"{y}-{m:02d} rows={len(df)}"


if __name__ == "__main__":
    start, end = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("2021-04", "2026-02")
    months = pd.period_range(start, end, freq="M")
    todo = [(p.year, p.month) for p in months]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for msg in ex.map(fetch_month, todo):
            print(msg, flush=True)
