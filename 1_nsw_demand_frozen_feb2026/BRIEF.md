# Brief: forecasting NSW's daily peak demand, with data to February 2026

Freddie · public data, fully reproducible

I built a day-ahead forecast of NSW's daily peak demand using data up to 28 February 2026, and nothing later, then scored it against AEMO's own forecast. Over the two test years, my model alone is level with AEMO, and a 30/70 blend of the two is 9% more accurate (p ≈ 10⁻⁹).

| Forecast | Test: Mar 2024 – Feb 2026 (n = 730) |
|---|---|
| AEMO pre-dispatch | 204 MW |
| My LightGBM model | 208 MW (level, p = 0.61) |
| Blend, 70% AEMO and 30% mine | 185 MW (9% better, p ≈ 10⁻⁹) |
| Blend, strictest weather-timing rule | 189 MW (7% better, p ≈ 10⁻⁶) |

## How the test works

The model only uses what was known at 1 pm the day before. That means archived weather forecasts, not the weather that actually happened. The training window, model settings and blend weight were all fixed on 2022–23, before the two test years, so the test years couldn't tune them. The blend wins because the two forecasts make different mistakes, so averaging cancels some of them.

## Other findings

- **Actual weather flatters the model.** Using it instead of forecasts makes the model look 8% better (p = 0.005).
- **Cold sensitivity.** From 2022 it's 30% higher than before (+119 MW/°C, 95% CI 96–141).
- **Whose weather matters.** Western Sydney beats coastal Sydney (out-of-sample R² 0.42 against 0.32).
- **Intervals.** The 80% intervals cover 77% of days, but under-cover heatwaves.

Two years of testing can't show how long the blend's edge lasts. AEMO's forecasts change over time, so it would need checking on new data.

[Full report](REPORT.md) · [Data and how to reproduce](README.md) · [Code](src/) · [Result tables](results/)
