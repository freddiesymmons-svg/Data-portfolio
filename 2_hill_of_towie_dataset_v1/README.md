# Hill of Towie's upgrades, re-evaluated on the operator's own data release (v1.0.0, March 2025)

Freddie (BSc Maths with Business, Newcastle University)
[Full report](REPORT.md) · [One-page brief](BRIEF.md) · [Portfolio index](../README.md)

## The question

Measuring a 1–5% gain from a turbine retrofit is hard. The wind never repeats, sensors drift and turbines shade each other. The upgrade itself can also change what the turbine's own wind sensor reads.

RES released Hill of Towie's data in March 2025 (v1.0.0) and published its upgrade results from that data in June 2025. Using exactly that release, I asked three questions:

1. Can RES's +4.3% for AeroUp on T13 be reproduced independently?
2. Does RES's +1.1% for TuneUp, from 5.5 months of data, stand out from noise?
3. Did the 2022–23 AeroUp roll-out to the other 20 turbines work as well?

## What I found

| Upgrade | RES reported | I found |
|---|---|---|
| AeroUp blade kit, trial turbine T13 | +4.3% | +3.3% (90% interval 1.9–4.7%). Confirmed, within RES's range |
| AeroUp on the other 20 turbines | not published | About +2% on the turbines near T13, the only ones measurable (roughly 0% to +4%). Probably worked, not proven |
| TuneUp pitch software | +1.1% | About 0% (90% CI roughly −1.3% to +1.2%). No sign of a gain. RES's spring-2023 baseline was a bad patch for those turbines |

## Data

- **Hill of Towie wind farm open dataset v1.0.0**, released 28 March 2025 by RES on behalf of TRIG under CC-BY-4.0. Zenodo [doi:10.5281/zenodo.14870023](https://doi.org/10.5281/zenodo.14870023). It holds 10-minute SCADA and alarm logs for 21 Siemens SWT-2.3-VS-82 turbines (January 2016 to August 2024), AeroUp install dates and logged downtime. The scripts cut the yearly zips at 1 September 2024 (`DATA_END` in `src/config.py`), the end of the v1.0.0 window. The dataset's changelog lists no corrections to data before then, so this is the same data as v1.0.0.
- **RES's results:** Clerc et al., *Open-source dataset and AEP validation from a real-world case study of turbine upgrades worth 5% AEP*, 20 June 2025. Their code is at [github.com/resgroup/hill-of-towie-open-source-analysis](https://github.com/resgroup/hill-of-towie-open-source-analysis). I used their northing corrections and reference choices only for comparison.
- **ERA5 reanalysis** from the [Open-Meteo archive API](https://open-meteo.com/en/docs/historical-weather-api), as an independent wind reference and for air density.

## How to reproduce

You'll need Python 3.13 with `pandas numpy polars pyarrow lightgbm matplotlib pyyaml tabulate`, and about 16 GB of disk space.

```
# download the yearly zips (2016.zip ... 2024.zip) and metadata from Zenodo into ~/rudi-data/hot/zips and /meta
cd src
python 01_extract_scada.py      # zips -> monthly Parquet (about 10 seconds per year, in parallel)
python 02_build_panel.py        # cleaning, flags, northing calibration from v1-window files only -> panel_v1.parquet
python 03_aeroup_t13.py         # Study 1
python 04_tuneup.py 60          # Study 2: TuneUp, 15 Mar-31 Aug 2024 (argument = bootstrap replicates)
python 04b_tuneup_mechanism.py  # Study 2b: pitch-angle mechanism check, monthly effect, permutation test
python 04c_tuneup_res_design.py # Study 2c: RES's exact design re-run, with design placebos
python 04d_tuneup_design_null.py # Study 2d: each design's noise from fake years 2017-21
python 05_aeroup_farm.py        # Study 3: farm-wide AeroUp roll-out
python 06_honest_uncertainty.py # intervals incl. turbine-to-turbine noise + calibration checks (seconds)
python 06b_t18_full_exclusion.py # TuneUp robustness: outlier T18 removed as unit and reference (~3 min)
python 07_reversal_null.py      # Study 3b reversal test re-run in no-upgrade years (~5 min)
```

## What's in the folder

The code is in `src/` in run order, with the estimators in `uplift.py`. The results are in `results/` and the charts in `figures/`.

## Tools and independence

The analysis is in Python, using pandas, polars, NumPy, SciPy, LightGBM and matplotlib. I wrote the code with help from Claude, an AI assistant. This is independent work, with no connection to RES or TRIG.
