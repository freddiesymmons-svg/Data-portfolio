# NSW electricity demand, with data frozen at February 2026

Freddie (BSc Maths with Business, Newcastle University)
[Full report](REPORT.md) · [One-page brief](BRIEF.md) · [Portfolio index](../README.md)

## The question

I asked three questions. What drives NSW's daily peak, and how has that changed since 2010? Standing at 1 pm the day before, can a transparent model forecast the peak as well as AEMO? And how much does using actual weather instead of forecasts flatter a model? I only used data published by early March 2026, ending 28 February 2026. That gives exactly two years of forecast testing (March 2024 to February 2026).

## What I found

Rooftop solar has cut midday grid demand by 35% since 2010, and 96% of daily peaks now come after 5 pm. Since 2022, each degree of cold adds about 30% more demand than before.

Over the 730 test days, my model alone is statistically level with AEMO's day-ahead forecast. A 30/70 mix of the two is 9% more accurate than AEMO (Diebold–Mariano p ≈ 10⁻⁹).

Giving the model the actual weather makes it look 8% better than it really is.

## Data (all public and free)

| Data | Source | Used for |
|---|---|---|
| NSW1 demand and price, Jan 2010 to Feb 2026 (30-minute, then 5-minute from Oct 2021) | [AEMO aggregated price and demand data](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data) | target variable |
| AEMO pre-dispatch forecasts, every run, Apr 2021 to Feb 2026 | AEMO MMSDM archive, `PREDISP_ALL_DATA/PREDISPATCHREGIONSUM` ([nemweb](https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/)) | benchmark, using the last run published by 13:00 the day before |
| Hourly weather at 12 NSW/ACT locations, 2010 onwards | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5/ERA5-Land reanalysis) | Part A and training |
| Archived day-ahead weather forecasts (GFS from Mar 2021, ECMWF IFS from Feb 2024) | [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), `*_previous_day1` (main) and `temperature_2m_previous_day2` (strict-timing check) | forecasting inputs |
| NSW public holidays | Python `holidays` package | calendar effects |

AEMO's archive is missing the October 2022 all-runs pre-dispatch file. That's outside the test period.

## How to reproduce

You'll need Python 3.13 with `pandas numpy scipy statsmodels scikit-learn lightgbm matplotlib polars pyarrow requests holidays tabulate`.

```
cd src
python 01a_build_demand.py            # needs the AEMO monthly CSVs (download loop in the docstring of 01a)
python 01b_download_aemo_forecasts.py 2021-04 2026-02
python 01c_download_weather.py        # Open-Meteo has an hourly quota; the script waits it out and caches per site
python 02_build_features.py
python 03_drivers.py                  # Part A: figures A1-A4 and results/A_drivers_summary.md
python 04_forecast.py                 # Part B: figures B1-B4 and results/B_forecast_summary.md
```

The analysis scripts cut the data at `DATA_END = 2026-03-01` (set in `src/config.py`), so later data is never used even if it's been downloaded. Raw data goes in `~/rudi-data/nsw/`; set `RUDI_DATA` to move it. AEMO timestamps are market time (AEST, UTC+10, no daylight saving), and weather is downloaded in UTC and converted.

## What's in the folder

The code is in `src/` in run order, and each script starts with a short explanation. The charts are in `figures/`, the tables and summaries in `results/`, and the write-up is `REPORT.md`.

## Tools

The analysis is in Python, using pandas, polars, NumPy, SciPy, statsmodels, LightGBM and matplotlib. I wrote the code with help from Claude, an AI assistant. Every number can be rebuilt from public data with these scripts.
