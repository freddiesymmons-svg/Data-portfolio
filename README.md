# Data and statistics work samples: Freddie

BSc (Hons) Mathematics with Business, Newcastle University. Based in Sydney.

This repository holds two applied studies and a university project. Each study starts from raw public data and ends with a conclusion I have tried hard to break. Each study folder contains a one-page brief, a full report and the code that produces every number in it.

| # | Study | The question | What I found | Read |
|---|---|---|---|---|
| 1 | NSW electricity demand, with data frozen at February 2026 | Using only data up to February 2026, can a transparent model built on public data improve on AEMO's day-ahead peak forecast? | On its own it is level with AEMO (p = 0.61). Blended 30/70 with AEMO's forecast, it cut AEMO's error by 9% over 730 test days (p ≈ 10⁻⁹) | [Brief](1_nsw_demand_frozen_feb2026/BRIEF.md), [report](1_nsw_demand_frozen_feb2026/REPORT.md) |
| 2 | Hill of Towie wind farm | Using the same data release the operator analysed, did its turbine upgrades deliver the gains it published? | The blade kit works (+3.3%, against a claimed +4.3%). The roll-out to other turbines gives about +2%, probably real but not proven. The pitch software shows no measurable gain (about 0%, against a claimed +1.1%) | [Brief](2_hill_of_towie_dataset_v1/BRIEF.md), [report](2_hill_of_towie_dataset_v1/REPORT.md) |
| 3 | Climate shocks and economic losses in Germany (university project) | Do extreme yearly weather values go with higher economic losses, 1980–2023? | A multiple regression on log losses explains about a fifth of the variation (adjusted R² 0.19, p = 0.02). Minimum temperature is the only predictor significant at the 5% level | [Slides (PDF)](Uni%20project/Do%20climate%20shocks%20induce%20economic%20shocks.pdf) |

## What I was trying to show

**Fair tests.** Both studies are built around one test that can't flatter the answer. The forecast only uses what was knowable at 1 pm the day before, and that means archived weather forecasts, not the weather that actually happened. The turbine study compares each upgraded machine with untouched neighbours that felt the same wind.

**Uncertainty I could defend.** I didn't trust any interval until I'd checked it against periods where the true effect was known to be zero. A bootstrap interval that only resampled weeks turned out to be less than half as wide as it should have been. The turbine report shows the correction.

**Comparison with expert claims.** Both studies are measured against a professional benchmark: AEMO's own forecasts in one, and RES's published results in the other. Where I disagree with them, I explain why.

**Failures left in.** Ideas that didn't work stay in the reports. I think they're as informative as the headline numbers.

## Reading guide

The two briefs take about two minutes each. The reports take around twenty minutes each, and both open with a non-technical summary. The README in each study folder lists the data sources and the order to run the scripts in `src/`. Raw data isn't stored here; the scripts download it from the public sources. The university project is a short slide deck.

## Tools and data

The two studies were done in Python (pandas, polars, NumPy, SciPy, statsmodels, LightGBM, matplotlib), with the code written with help from Claude, an AI assistant. The university project was done in R.

The NSW study uses AEMO's public market data (price and demand, and the MMSDM pre-dispatch archive), plus Open-Meteo weather, which covers ERA5 reanalysis and archived forecasts (CC-BY-4.0). The wind study uses version 1.0.0 of the Hill of Towie open dataset, published by RES on behalf of TRIG (Zenodo, doi:10.5281/zenodo.14870023, CC-BY-4.0). The wind work is independent and isn't endorsed by RES or TRIG.
