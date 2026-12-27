"""Shared paths and constants for the Hill of Towie upgrade study."""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("RUDI_DATA", Path.home() / "rudi-data")) / "hot"
ZIP_DIR = DATA_ROOT / "zips"          # yearly SCADA zips from Zenodo (Hill of Towie open dataset)
META_DIR = DATA_ROOT / "meta"
PQ_DIR = DATA_ROOT / "parquet"        # columnar extracts (fast to reload)
ERA5_DIR = DATA_ROOT / "era5"
PROJECT_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
for d in (PQ_DIR, FIG_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

TURBINES = [f"T{i:02d}" for i in range(1, 22)]
STATION_OFFSET = 2304509               # StationId = turbine number + 2304509
RATED_KW = 2300

# Upgrade events (Zenodo record description + Hill_of_Towie_AeroUp_install_dates.csv)
T13_AEROUP_END = "2021-09-29 18:00"    # works 23-29 Sep 2021
TUNEUP_START = "2024-03-14 17:00"      # 8 turbines on 14 Mar 2024 ...
TUNEUP_T21 = "2024-05-02 00:00"        # ... and T21 on 2 May 2024
TUNEUP_TEST = ["T02", "T03", "T06", "T08", "T09", "T13", "T16", "T20", "T21"]
HEAVY_CURTAILMENT = ("2022-09-03", "2023-02-12")   # flagged by RES as 'lots of curtailment'

# ---------------------------------------------------------------------------
# DATA VINTAGE: this project uses only what was in dataset v1.0.0
# (Zenodo 10.5281/zenodo.14870023, released 28 March 2025): SCADA 2016-01 to 2024-08.
# That is the data RES used for its June 2025 report. Everything later is cut off
# at load time, so no result can depend on it.
DATA_END = "2024-09-01"


def load_panel(columns=None, start=None):
    """Read only rows in [start, DATA_END) straight from Parquet (predicate pushdown):
    later data are never even loaded, and memory use stays low."""
    import pandas as pd
    f = [("ts", "<", pd.Timestamp(DATA_END))]
    if start is not None:
        f.append(("ts", ">=", pd.Timestamp(start)))
    return pd.read_parquet(PQ_DIR / "panel_v1.parquet", columns=columns, filters=f)
