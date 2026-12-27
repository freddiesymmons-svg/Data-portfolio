# How well does weather predict NSW electricity demand? (data to February 2026)
### What drives demand since 2010, and a day-ahead forecast tested against the grid operator

*Freddie. This study uses only data published by early March 2026, ending 28 February 2026, which gives two full years of forecast testing (March 2024 to February 2026). Every number comes from the scripts in `src/`, run on public data.*

---

## In short

AEMO has to predict tomorrow's electricity demand in NSW every day. Too low and there's a blackout risk; too high and money is wasted. Demand usually sits at 7,000–8,000 MW and peaks above 13,000 MW. Actual demand and AEMO's forecasts are both published free every half hour.

AEMO has warned for years that rooftop solar is pushing midday demand down, and expects electric heating to push winter demand up. It doesn't put a checkable number on either. So:

| Question | How I answered it | What I found |
|---|---|---|
| What has rooftop solar done to daily demand? | Averaged demand at each time of day, year by year | Midday demand down 35% (2010 to 2025). Evening down only 5%. 96% of daily peaks now come after 5 pm |
| Does cold matter more than it used to? | Regression of the peak on degrees of cold, before and after 2022 | 30% more demand per degree since 2022. Consistent with electric heating replacing gas, but not proof of the cause |
| Can I forecast tomorrow better than AEMO? | A model given only what was known at 1 pm the day before, tested on 730 days it never saw | Alone, statistically level with AEMO (2% worse, p = 0.61). Mixed 30% mine and 70% AEMO's, 9% better (p ≈ 10⁻⁹) |

The mix wins because the two forecasts make different mistakes, so averaging cancels some of them.

Give the model the actual weather, which nobody has a day in advance, and it looks 8% better than it really is.

---

## Summary

1. **Rooftop solar has reshaped the day, but not the peak.** Average midday grid demand fell 35% from 2010 to 2025 (9.6 to 6.2 GW). Evening demand barely moved: 9.8 to 9.4 GW, and between 8.9 and 9.4 GW since 2013. The share of daily peaks after 5 pm rose from 54% to 96%. Annual grid energy fell 13%, but the year's highest peak hardly changed (13.8 GW in 2010, 13.7 GW in 2024).
2. **Demand has become more sensitive to cold.** Controlling for the calendar and the trend, each degree of cold below 16 °C adds 119 MW more to the daily peak from 2022 than before. That's +30%, with a 95% CI of 96–141 MW and p ≈ 10⁻²⁵. Cooling sensitivity rose too, by 99 MW/°C (+19%, CI 60–138).
3. **Western Sydney's temperature explains demand better than Sydney's.** Out of sample (2023 to February 2026), Parramatta alone explains 42% of weather-driven variation, coastal Sydney 32%, and the population-weighted index 45%.
4. **On its own, a transparent public-data model is level with AEMO. Combined with AEMO, it's clearly better.** These are forecasts of each day's peak, made at 1 pm the day before, over 730 test days (March 2024 to February 2026):

   | Forecast | Mean absolute error | Compared with AEMO |
   |---|---|---|
   | AEMO's day-ahead forecast (pre-dispatch, last run before 1 pm) | 204 MW | |
   | My LightGBM model, archived ECMWF forecasts | 208 MW | 2% worse, not significant (p = 0.61) |
   | 70% AEMO + 30% my model (weight fixed on 2022–23) | 185 MW | 9% better (p ≈ 10⁻⁹) |
   | Same blend, strictest weather-timing rule | 189 MW | 7% better (p ≈ 10⁻⁶) |

5. **Actual weather flatters a model.** With the actual weather of the forecast day, the model scores 193 MW. That looks 5% better than AEMO's 204, though the difference isn't significant (p = 0.2). With the forecasts that existed at the time, it scores 208 MW. The 8% gap is significant (p = 0.005).

---

## 1. Data and cleaning

| Source | What | Notes |
|---|---|---|
| AEMO price-and-demand files | NSW1 operational demand, 1 January 2010 to 28 February 2026 | 283,344 half-hours after harmonising, none missing |
| AEMO MMSDM `PREDISPATCHREGIONSUM` (all runs) | AEMO's own demand forecasts, April 2021 to February 2026 | October 2022 is missing from the archive (outside the test period). Every test day has an AEMO forecast |
| Open-Meteo / ERA5 | Hourly weather at 12 NSW/ACT sites | Downloaded in UTC, converted to market time |
| Open-Meteo Previous Runs | Archived GFS (from 2021) and ECMWF (from February 2024) forecasts | The forecasts that existed at the time. No test day is missing an ECMWF forecast |

From October 2021, AEMO data comes in 5-minute intervals. A 5-minute maximum is spikier than a 30-minute one and would create a fake step in the peaks, so everything is averaged to 30 minutes. AEMO uses AEST all year with no daylight saving, so weather is downloaded in UTC and converted. The interval labelled 00:00 belongs to the previous day. Every script drops anything after 28 February 2026 when it loads the data (`DATA_END` in `config.py`), so no result can depend on later data.

## 2. Part A: what drives demand, and how has that changed?

### 2.1 The temperature curve
![A1](figures/A1_demand_vs_temperature_by_era.png)

Demand is U-shaped in temperature, with the low point around 18–19 °C. The whole curve dropped between 2010–13 and 2014–17, probably through efficiency, high prices and industrial closures, and has stayed roughly put since.

### 2.2 Sensitivity year by year
![A2](figures/A2_yearly_sensitivity.png)

I ran one regression per year, 2010–2025. Each models the daily peak on heating degrees, cooling degrees and day of week, with autocorrelation-robust (HAC) errors.

The weather-neutral peak went from 9.9 GW in 2010 to 8.6 GW in 2021, then to about 8.8 GW in 2022–25. Heating sensitivity rose from about 375 MW/°C (the 2010–14 average) to about 475 MW/°C (2020–25). Pooled, with a 2022+ interaction, heating is up 119 MW/°C (CI 96–141) and cooling up 99 MW/°C (CI 60–138).

The slope of "extra MW per degree of cold" is about 119 MW steeper after 2022, or 30% more. Its interval sits nowhere near zero. HAC errors widen it to allow for cold days coming in runs. These are associations, though: heat pumps, working from home, population and prices all changed together.

### 2.3 The duck curve
![A3](figures/A3_daily_profile_shift.png)

| | 2010 | 2016 | 2020 | 2025 |
|---|---|---|---|---|
| Mean midday demand (11:00–14:00) | 9.6 GW | 8.4 GW | 7.5 GW | 6.2 GW |
| Mean evening demand (17:00–20:00) | 9.8 GW | 9.1 GW | 9.1 GW | 9.4 GW |
| Share of daily peaks after 5 pm | 54% | 65% | 83% | 96% |
| Annual grid energy | 75.8 TWh | 70.1 TWh | 67.7 TWh | 65.7 TWh |

Operational demand is measured after rooftop solar, so the midday slump is household panels, not lower usage. The grid still has to meet a ~9 GW peak just after sunset. January and February 2026 are in the data, but I left them out of the year comparisons because they cover summer only.

### 2.4 Whose weather matters?
![A4](figures/A4_whose_weather.png)

Each temperature index was fitted on 2018–22 and scored on January 2023 to February 2026, using demand with calendar effects removed:

| Temperature index | Out-of-sample R² |
|---|---|
| Learned non-negative site weights | 0.470 |
| Population-weighted, 12 sites (used in the models) | 0.446 |
| All 12 sites as separate variables (48 terms) | 0.446 |
| Parramatta (western Sydney) alone | 0.424 |
| Sydney (coastal) alone | 0.321 |
| Albury alone | 0.051 |

Inland western Sydney wins because that's where most people live, and it has the hottest summers and coldest nights. Learning the weights adds only 0.02 and they're unstable, so I kept the population-weighted index.

## 3. Part B: a day-ahead forecast with no peeking

### 3.1 The rules
I forecast the highest 30-minute demand on day D at 13:00 on D-1, which is when AEMO's day-ahead pre-dispatch run comes out (median 12:33). The model can use demand up to the end of D-2, D-1's morning demand up to 12:30, the calendar, and weather forecasts already issued. It's refitted monthly on earlier data only. The training window, model settings and blend weight were fixed on 2022–23 and never on the test period. I compare a linear regression (degree days, interactions, lags) with LightGBM on the same inputs.

### 3.2 Results
![B1](figures/B1_test_accuracy.png)

| Model (test: Mar 2024 – Feb 2026, n = 730 days) | MAE (MW) | MAPE | MAE, top 10% demand days | MAE, days ≥ 32 °C |
|---|---|---|---|---|
| Blend: 70% AEMO + 30% LightGBM | 185 | 1.9% | 295 | 428 |
| Blend, strict timing | 189 | 1.9% | 311 | 437 |
| AEMO pre-dispatch | 204 | 2.1% | 292 | 413 |
| LightGBM, ECMWF forecast | 208 | 2.1% | 365 | 568 |
| Linear, ECMWF forecast | 258 | 2.7% | 364 | 553 |
| Same day last week | 876 | 9.1% | 1,510 | 2,490 |

| Diebold–Mariano test against AEMO | Difference | p |
|---|---|---|
| Blend | −18.4 MW/day | 1.4×10⁻⁹ |
| Blend, strict timing | −14.8 MW | 7×10⁻⁷ |
| LightGBM alone | +4.7 MW | 0.61 (no significant difference) |

The blend is 0.3 × my forecast + 0.7 × AEMO's, so 7,400 and 7,600 MW give 7,540 MW. I picked the split by trying every option on 2022–23 only, then locked it before the test. Over 730 unseen days the average miss was 185 MW for the blend, 204 for AEMO and 208 for my model. If the blend and AEMO were really equally good, a gap this large would turn up about once in a billion times.

There's one exception. On the very highest-demand days and the hottest days, AEMO alone is still slightly better. It probably has information I don't, like rooftop-solar forecasts and large customers' plans.

### 3.3 The leakage gap
![B2](figures/B2_leakage_gap.png)

| Weather given to the model | LightGBM MAE |
|---|---|
| Actual weather (impossible in practice) | 193 MW |
| ECMWF day-ahead forecast | 208 MW |
| ECMWF, strictly the run available by 13:00 | 220 MW |
| GFS day-ahead forecast | 246 MW |

About 8% of the apparent skill goes once the model has to use forecasts. With actual weather it would seem to beat AEMO by 5%, which isn't real. The weather model matters too. ECMWF's day-ahead maximum temperature is off by 0.45 °C on average. GFS is off by 1.09 °C and runs 0.85 °C warm, which is worth 37 MW. And timing matters. Open-Meteo's "previous day" forecast for the afternoon of D came out a few hours after 13:00 on D-1. The 48-hour-old run, which was certainly available, costs 12 MW more. I report both.

Two ideas failed, and I've kept them in. Training on deliberately noisy weather ("AUGMENTED") made LightGBM 10 MW worse (p = 0.04) and the linear model 20 MW worse (p = 0.006). ECMWF is already accurate, so the noise mostly blurred things. The augmentation is random: two runs with different random draws gave 10 and 16 MW worse for LightGBM, so the conclusion doesn't hang on the draw. Training on past GFS forecasts did worse still, because the model picked up GFS's warm bias.

### 3.4 How uncertain is a forecast?
![B3](figures/B3_heatwave_window.png)

An 80% prediction interval built from the blend's own past errors (rolling conformal, 365-day window) covered 77.0% of days, with a mean width of about 524 MW. In summer (Q1) it covered 72%, and on days at or above 32 °C only 39%. Calibrating separately for cold, mild and hot forecast days widens hot-day bands from 539 to 891 MW and lifts hot-day coverage to 55%. It's an improvement, but with only 49 test days at 32 °C or above, it isn't solved.

Error propagation ([B4](figures/B4_error_propagation.png)): each 1 °C of temperature-forecast error adds about 62 MW of demand error (CI 23–101). ECMWF also under-forecasts the hottest days by about 0.5 °C.

## 4. Limitations
- **Region and measure:** NSW1 includes the ACT, and operational demand excludes rooftop solar.
- **Inputs:** temperature only. There are no solar-radiation or humidity forecasts, because archived GFS lacks them before 2024.
- **Test length:** two years. The hot-day statistics rest on 49 days.
- **Target:** daily peak only, not the full profile or the time of the peak.
- **AEMO comparison:** this tests one AEMO product (the 13:00 pre-dispatch run). AEMO's later runs are more accurate.
- **Observed weather:** the "weather two days ago" input comes from ERA5 reanalysis, which is published about five days late. It stands in for the station readings a forecaster would have on the day. The effect is small, since the day-ahead forecasts carry most of the weather signal.
- **Multiple testing and forking paths:** about 20 forecast comparisons are reported. The blend's p ≈ 10⁻⁹ survives a Bonferroni correction easily. I came up with the idea of blending after early results showed my model trailing AEMO, but its weight was fixed on 2022–23 only.
- **Stability:** two years of testing can't show how long the blend's edge lasts. AEMO's forecasts change over time, so it would need checking on new data.

## 5. What I'd do next
1. Add solar-radiation forecasts (archived from 2024) and model the time of the peak.
2. Model forecast uncertainty directly, for example with ensemble weather spread, so intervals widen when the weather is uncertain.
3. Repeat the study for Victoria and Queensland.
4. Keep scoring the blend on new months to see whether its edge lasts.

## Reproducibility
`src/03_drivers.py` (Part A) and `src/04_forecast.py` (Part B) write `results/A_drivers_summary.md` and `results/B_forecast_summary.md`. The data cut-off is `DATA_END` in `src/config.py`. The run order and downloads are in the README.
