"""Shared paths and settings for the NSW demand project.

Raw data is kept outside OneDrive (it is large and re-downloadable).
Set the environment variable RUDI_DATA to change where it lives.
"""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("RUDI_DATA", Path.home() / "rudi-data")) / "nsw"
AEMO_DIR = DATA_ROOT / "aemo"            # monthly PRICE_AND_DEMAND csv files
MMSDM_DIR = DATA_ROOT / "mmsdm"          # AEMO archived forecasts (predispatch)
WEATHER_DIR = DATA_ROOT / "weather"      # Open-Meteo downloads
PROCESSED_DIR = DATA_ROOT / "processed_early2026"   # this study's own intermediate files

PROJECT_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"

for d in (AEMO_DIR, MMSDM_DIR, WEATHER_DIR, PROCESSED_DIR, FIG_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Weather sites standing in for where NSW+ACT electricity is consumed.
# Weights = approximate resident population (millions, ABS 2021 census, rounded).
# They are an informed approximation, and the analysis also *learns* weights
# from data to test them (see 03_models.py).
SITES = {
    # name:            (lat,      lon,     pop_m)
    "sydney_east":     (-33.87, 151.21, 1.60),
    "parramatta":      (-33.81, 151.00, 1.70),
    "penrith":         (-33.75, 150.69, 0.95),
    "liverpool":       (-33.92, 150.92, 1.05),
    "newcastle":       (-32.93, 151.75, 0.75),
    "gosford":         (-33.43, 151.34, 0.35),
    "wollongong":      (-34.42, 150.89, 0.32),
    "canberra":        (-35.28, 149.13, 0.46),
    "wagga":           (-35.12, 147.37, 0.30),
    "dubbo":           (-32.25, 148.60, 0.30),
    "tamworth":        (-31.09, 150.93, 0.30),
    "albury":          (-36.08, 146.92, 0.30),
}

# AEMO market time is AEST (UTC+10) all year round - no daylight saving.
MARKET_TZ = "Etc/GMT-10"

# ---------------------------------------------------------------------------
# DATA VINTAGE: only data published by early March 2026 is used - AEMO demand,
# AEMO pre-dispatch forecasts and weather up to and including 28 Feb 2026.
# Everything later is cut off at load time, so no result can depend on it.
DATA_END = "2026-03-01"
OUT_DIR = PROCESSED_DIR
