"""Extract the columns we need from the yearly SCADA zips into monthly Parquet.

Why this is fast: each year is ~6 GB of CSV across 13 tables, but the analysis
needs ~35 columns from 6 tables. We stream each monthly CSV straight out of the
zip (no unzipping to disk), parse only the wanted columns with Polars (a
multi-threaded, columnar CSV reader), join the tables on (TimeStamp, StationId)
and write compressed Parquet. Months are processed in parallel processes (3, to fit in ~3 GB of free RAM).
A full year goes from ~6 GB CSV to ~40 MB Parquet and reloads in well under a second.
"""
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import polars as pl

from config import PQ_DIR, ZIP_DIR

WANT = {
    "tblSCTurbine": ["wtc_AcWindSp_mean", "wtc_AcWindSp_stddev", "wtc_PrWindSp_mean", "wtc_SeWindSp_mean",
                     "wtc_NacelPos_mean", "wtc_YawPos_mean", "wtc_PitcPosA_mean", "wtc_PitcPosA_min",
                     "wtc_PitcPosB_mean", "wtc_PitcPosC_mean", "wtc_GenRpm_mean", "wtc_MainSRpm_mean",
                     "wtc_PowerRef_endvalue", "wtc_ActualWindDirection_mean", "wtc_WTOperSt_endvalue"],
    "tblSCTurGrid": ["wtc_ActPower_mean", "wtc_ActPower_min", "wtc_ActPower_max", "wtc_ActPower_stddev"],
    "tblSCTurTemp": ["wtc_AmbieTmp_mean", "wtc_NacelTmp_mean"],
    "tblSCTurFlag": ["wtc_ScInOper_timeon", "wtc_ScReToOp_timeon", "wtc_ScTurSto_timeon", "wtc_ScEnvSto_timeon",
                     "wtc_ScGrdSto_timeon", "wtc_ScComSto_timeon", "wtc_ScYawOpe_counts"],
    "tblSCTurDigiIn": ["wtc_PowerRed_timeon"],
}
KEY = ["TimeStamp", "StationId"]


def read_table(zf: zipfile.ZipFile, name: str, cols: list[str]) -> pl.DataFrame | None:
    try:
        raw = zf.read(name)
    except KeyError:
        return None
    header = raw[:20000].split(b"\n", 1)[0].decode().strip().split(",")
    use = KEY + [c for c in cols if c in header]
    schema = {"TimeStamp": pl.Utf8, "StationId": pl.Int64, **{c: pl.Float64 for c in use[2:]}}
    df = pl.read_csv(io.BytesIO(raw), columns=use, schema_overrides=schema, ignore_errors=True,
                     low_memory=True)
    del raw
    df = df.with_columns(pl.col("TimeStamp").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False))
    return df.unique(subset=KEY, keep="first")


def extract_month(year: int, month: int) -> str:
    out = PQ_DIR / f"scada_{year}_{month:02d}.parquet"
    if out.exists():
        return f"{year}-{month:02d} cached"
    with zipfile.ZipFile(ZIP_DIR / f"{year}.zip") as zf:
        names = set(zf.namelist())
        tag = f"_{year}_{month:02d}.csv"
        if f"tblSCTurbine{tag}" not in names:
            return f"{year}-{month:02d} absent"
        merged = None
        for table, cols in WANT.items():
            t = read_table(zf, f"{table}{tag}", cols)
            if t is None:
                continue
            merged = t if merged is None else merged.join(t, on=KEY, how="full", coalesce=True)
        tmp = out.with_suffix(".tmp")
        merged.sort(KEY).write_parquet(tmp, compression="zstd")
        # alarm log (event list) and farm-level grid meter
        if f"tblAlarmLog{tag}" in names:
            al = pl.read_csv(io.BytesIO(zf.read(f"tblAlarmLog{tag}")), infer_schema_length=0)
            al.write_parquet(PQ_DIR / f"alarms_{year}_{month:02d}.parquet")
        if f"tblGridScientific{tag}" in names:
            g = pl.read_csv(io.BytesIO(zf.read(f"tblGridScientific{tag}")), infer_schema_length=0,
                            columns=["TimeStamp", "Station", "ActivePowerMean", "ActiveEnergy"])
            g.write_parquet(PQ_DIR / f"grid_{year}_{month:02d}.parquet")
        tmp.replace(out)               # atomic: a crash never leaves a half-written 'cached' file
    return f"{year}-{month:02d} rows={merged.height}"


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or list(range(2016, 2025))
    jobs = [(y, m) for y in years if (ZIP_DIR / f"{y}.zip").exists() for m in range(1, 13)]
    with ProcessPoolExecutor(max_workers=int(__import__("os").environ.get("HOT_WORKERS", 3))) as ex:
        futs = {ex.submit(extract_month, y, m): (y, m) for y, m in jobs}
        for f in as_completed(futs):
            print(f.result(), flush=True)
