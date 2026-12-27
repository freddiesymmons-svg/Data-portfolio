# Did the upgrades deliver? Hill of Towie, re-evaluated on the operator's own data release

*Freddie. Data: Hill of Towie open dataset v1.0.0, released 28 March 2025 by RES on behalf of TRIG (CC-BY-4.0). It's the same data RES used for its June 2025 report, and this analysis deliberately uses nothing else. This is independent work with no connection to RES or TRIG.*

---

## In short

Hill of Towie is a 21-turbine wind farm in Scotland. In March 2025 its operator, RES, released ten years of turbine data publicly. In June 2025 it published how much extra electricity two upgrades had produced. AeroUp, bolt-on pieces that help air flow over the blades, gave +4.3% on the trial turbine, T13. TuneUp, a software change to how the blades pitch into the wind, gave +1.1%. RES didn't report what AeroUp did on the other 20 turbines. Using the same data release RES used, I checked both claims and had a go at the missing one.

The problem with "before and after" comparisons is that some months are windier than others. So I give each upgraded turbine a twin. A model learns from the period before the upgrade how the turbine tracks its un-upgraded neighbours, which feel the same wind. After the upgrade, the model predicts what the turbine would have made without it. To see how much "effect" the method invents by chance, I run the same analysis on untouched turbines and on dates when nothing happened, where the right answer is 0%.

| Upgrade | RES said | I found | In plain words |
|---|---|---|---|
| AeroUp on T13 | +4.3% | +3.3% | It works. Slightly lower than RES, but inside their uncertainty range |
| AeroUp roll-out to the other 20 | not published | About +2% on the turbines near T13 (roughly 0% to +4%) | Probably worked, not proven. Chance alone gives a result this big about 1 time in 14. Only T13's nearest 4–6 neighbours could be measured |
| TuneUp | +1.1% | About 0% (roughly −1.3% to +1.2%) | No evidence of a gain. RES's figure is probably flattered by an unusually poor "before" period. This data alone can't rule out a gain of about 1% |

My AeroUp figure differs from RES's mostly because of method. RES used the industry-standard binned method, and when I ran it myself I also got 4.4–5.4%. But on turbines that were never upgraded, it strays about 2.6 times further than my model. My TuneUp figure differs because of the baseline. RES compared March to August 2024 with the same months of 2023. In spring 2023, the turbines that later got TuneUp were running 1–2% below normal while the last AeroUp installs finished. In 2024 they probably just returned to normal, and measured from that dip, normal looks like a gain.

---

## Summary

| Upgrade | RES result | This study | Verdict |
|---|---|---|---|
| AeroUp blade kit on trial turbine T13 (Sep 2021) | +4.3% (90% CI 3.3–5.3) | +3.3% (90% interval 1.9–4.7 including turbine-to-turbine noise; 2.6–4.1 time noise only). +3.2 to +3.6% across reference sets and windows. ERA5-based check +4.6% | Confirmed. 4.3 placebo SDs above the 20 untreated turbines |
| AeroUp roll-out to the other 20 turbines (2022–23) | not published | About +2% for T13's nearest 4–6 neighbours, the only ones measurable (+1.9% reversal test; 90% interval roughly 0 to +3.8% from 41 no-upgrade runs of the same test). The ERA5 route gives +0.4%, too noisy to decide | Probably positive, not proven. Can't tell whether it was smaller than on T13 |
| TuneUp pitch software on 9 turbines (Mar 2024) | +1.1% (90% CI 0.2–2.0) | ≈0% (−0.05%, 90% CI −1.27 to +1.17). Across four designs: −0.05, −0.02, +0.29, +1.30% | No evidence of a gain. The smallest effect detectable at 80% power is about 1.8%, so RES's +1.1% can be neither confirmed nor excluded by this measurement |

Three findings about method came out of this.

**The turbine's own anemometer reverses the sign.** Against its own nacelle wind sensor, T13's upgrade looks like a 7.3% loss. The real effect is a gain of about 3.3%; the upgrade changes the airflow over the sensor.

**The method matters.** The LightGBM counterfactual is 2.6 times more precise than the binned method. Across the 20 untreated turbines, the placebo spread is SD 0.79% against 2.05%.

**The TuneUp result depends on the baseline.** RES's same-months-of-2023 baseline catches a period when the TuneUp turbines were underperforming (−2.0% in May 2023, −1.3% in June). With a clean baseline, the effect is about zero. Run on years with no upgrade, RES's design produces "effects" of up to ±0.8%.

---

## 1. Data and cleaning

The farm has 21 Siemens SWT-2.3-VS-82 turbines (2.3 MW, 82 m rotor). Version 1.0.0 holds 10-minute SCADA from January 2016 to August 2024. That's nine yearly zips and 9.45 million turbine-intervals, plus alarm logs, AeroUp install dates and logged downtime. I stream the CSVs straight out of the zips, read only the 25 or so columns needed (with polars), and write compressed Parquet in parallel, at about 10 seconds a year. Each analysis reads only the date range it needs (predicate pushdown), which keeps memory use low.

The cut-off is `DATA_END = 2024-09-01` in `src/config.py`. The cleaned panel, including the weekly wind-direction calibration, is rebuilt from v1-window files only (`02_build_panel.py` writes `panel_v1.parquet` in about 60 seconds), so nothing after the v1.0.0 window is ever read. Building it this way caught a small leak: a centred rolling median had pulled a few days of September 2024 into the last two weeks of August. The effect was negligible, but it's closed.

An interval counts as normal operation only if:
- the turbine ran the full 600 seconds, with no error, environmental, grid or communication stop;
- pitch and rotor speed were in range;
- there was no logged downtime or icing, and it was at least 2 °C;
- no power limit was active.

That keeps 48–59% of intervals, depending on the year.

| Issue | What I found | How I handled it |
|---|---|---|
| Persistent power limits on T16 and T17 | T16 runs with a reduced setpoint about 60% of the time, T17 about 27% | Strict filter for the turbine being tested. For reference turbines, a limit only counts when it binds (power within 200 kW of it) |
| Wind-direction calibration | Nacelle direction sensors are misaligned and drift over time | Weekly calibration against ERA5. Agrees with RES's published corrections to within 1.9° (median) |
| AeroUp install periods | Some turbines were fitted in two phases (July 2022, April–May 2023) | Each turbine's works period is excluded |
| Heavy curtailment | September 2022 to February 2023 | Never used as a baseline |

## 2. Method

1. **Train.** Before the upgrade, LightGBM learns to predict the test turbine's power. It uses the power and wind speed of nearby un-upgraded turbines, plus wind direction, turbulence, air density and time of day.
2. **Predict.** After the upgrade, the frozen model gives the counterfactual, and uplift = actual energy ÷ predicted energy − 1.
3. **Weight.** Results are weighted to the long-term wind-speed distribution in 1 m/s bins.

The checks are:
- space placebos on turbines that weren't upgraded;
- time placebos on dates when nothing happened;
- treated mean minus untreated mean, to remove weather and drift common to all turbines;
- a moving-block bootstrap (7-day blocks, resampled jointly across turbines) and permutation tests across turbines;
- pre-period cross-validation, which found about 0.0% "uplift", as it should.

The binned method sorts every 10 minutes into wind-speed buckets and compares average output before and after. It's standard. But each bucket lumps together quite different winds, it uses a single input, and it relies on jumpy wind sensors. My model uses exact values and several inputs, including neighbours' power output, a much smoother signal.

## 3. Study 1: AeroUp on T13
![S1](figures/S1_aeroup_t13_vs_placebos.png)

| Run | Uplift (long-term weighted) | 90% CI |
|---|---|---|
| RES's references (T09, T11, T12, T14), RES's window to August 2022 | +3.43% | 2.83–4.60 |
| References T09, T12, T14 | +3.64% | 2.79–4.80 |
| 6 nearest turbines, window ending before any other turbine was touched | +3.25% | 2.59–4.08 |
| RES's references, same window | +3.34% | 2.63–4.09 |
| Classic binned method (same data) | +4.4 to +5.4% | |
| Naive own-anemometer method | −7.3 to −7.9% | |

On the 20 untreated turbines, the mean was −0.19%, the SD 0.79% and the range −2.1 to +1.1%. T13 sits 4.3 SDs above them, first of 21. Fake upgrades in September of 2017–2020 gave −1.19, +0.99, −0.08 and −0.03%. Against an ERA5 model, with no turbine used as a reference, T13 rose by 3.5% while the others changed by −1.1%, a difference of +4.6%.

AeroUp on T13 worked. My +3.3% is a little below RES's +4.3% but inside their confidence interval. The binned method reads higher (+4.4–5.4%). On untreated turbines, though, it reads 0.5% high on average (not significant on its own) and is 2.6 times noisier.

| Method | Correct answer | What it said across the 20 untouched turbines | Typical spread (SD) |
|---|---|---|---|
| Binned (RES-style) | 0% | −3.5% to +3.3% | 2.05% |
| My model | 0% | −2.1% to +1.1% | 0.79% |

T13's +3.3% is higher than all 20 fakes. Most of the gap to RES's 4.3% is method, and the two ranges overlap. The own sensor gives −7% because it sits behind the blades, so the upgrade changes the airflow reaching it.

## 4. Study 2: TuneUp

### 4.1 Was TuneUp actually on?
![pitch](figures/S2b_pitch_mechanism.png)

TuneUp changes the blade-pitch schedule, so I tracked the median pitch at a fixed operating point (600–1,400 kW) for each turbine, week by week. On 15 March 2024, pitch shifts by about −0.55° on the nine TuneUp turbines and by 0.00° on the untreated ones. TuneUp went in as documented, with T21 following in May. The shift stays in place to the end of the v1.0.0 data on 31 August 2024. So the treated-versus-untreated comparison is clean for the whole post-period, 15 March to 31 August 2024, which is exactly RES's window.

### 4.2 The effect

The baseline runs from June 2023 to 14 March 2024: after every AeroUp install, and immediately before TuneUp. The references are the four nearest never-treated turbines, and the effect is the treated mean minus the untreated mean.

![S2](figures/S2_tuneup.png)

*The right-hand histogram and per-turbine error bars in the figure show time-sampling noise only. The full uncertainty, including turbine-to-turbine drift, is about twice as wide (see the table and `results/S4_uncertainty.md`).*

| Estimate | TuneUp effect (placebo-corrected) |
|---|---|
| ON: 15 March to 31 August 2024 | −0.05% (90% CI −1.27 to +1.17, Welch across turbines; time-noise-only bootstrap −0.50 to +0.37) |
| Mean "uplift" of 12 untreated turbines | +0.27% (SD 1.97%) |
| Mean uplift of 9 TuneUp turbines | +0.21% |

![monthly](figures/S2b_tuneup_monthly.png)

Month by month, the ON period (orange) looks like the pre-period (grey). Pre-months average −0.06% (SD 0.76), and ON months −0.12%.

**Permutation test.** Relabelling which 9 of the 21 turbines were "treated", 100,000 times, gives a one-sided p of 0.52.

**Precision.** The standard error is 0.70%, far bigger than the week-resampling bootstrap's 0.26%, because each turbine drifts individually against its references. The smallest effect detectable at 80% power is about 1.8%, so a true +1.1% would only show up about 43% of the time.

**I checked that precision.** In five years with no upgrade (2017–21, true effect 0), tested under two designs, the fake effects were typically 0.58% and 0.86%. The Welch standard errors predicted 0.57% and 0.72%. The bootstrap's 0.26% would have been far too small. Five years per design is only a rough check, but the exact permutation over all 293,930 ways of choosing 9 of 21 turbines gives an SD of 0.73%, which agrees.

**Robustness.** One untreated turbine, T18, shows +4.9%. Without it, the effect is +0.37% (SE 0.59). Removing it as a reference for five other turbines too gives +0.34% (SE 0.53). A rank-based estimate gives +0.23% (90% CI −1.02 to +1.50). However T18 is handled, the estimate lies between 0% and +0.4%, and every interval contains both 0% and +1.1%.

**Where on the power curve.** TuneUp turbines did about 0.5% better at 5–8 m/s, where the pitch change acts, and 0.3–0.5% worse at 11–13 m/s. That fits a partial-load gain, but no single bin is significant and the net effect is about zero.

So what does "about 0%" tell you? What I measured is about 0%, likely somewhere between −1.3% and +1.2%. The tool can reliably pick up gains of about 1.8% or more, but not necessarily smaller ones. RES's +1.1% is therefore neither confirmed nor ruled out by the measurement alone. The case against it comes from section 4.3. Resampling weeks alone would give a narrower ±0.45% range, but that misses the larger noise from turbines drifting individually.

### 4.3 Why is RES's number higher? Baseline choice and design noise

RES compared March to August 2024 with the same months of 2023, using fixed reference turbines in three zones. I re-ran that design. With RES's exact reference structure, the nine test turbines show +3.0%, but the untreated references, tested against each other, show +1.7%. Placebo-corrected, that's +1.3%, close to RES's +1.1%. With the same calendar and my reference rule (the four nearest untreated turbines), every turbine looks about 2.2% better in 2024 than in 2023, and the placebo-corrected effect is −0.02%.

The 2023 baseline is disturbed. The last AeroUp installs ran until 26 May 2023, so many turbine pairs lose spring 2023 entirely. Relative to a model trained on the clean baseline, the TuneUp turbines were underperforming in May (−2.0%), June (−1.3%) and July (−0.9%) 2023. The untreated turbines dipped much less (June −0.2%, July −0.4%).

How noisy is each design? I ran each one on all 21 turbines in five years when nothing was installed (2017–21):

![S2d](figures/S2d_design_null.png)

| Design (placebo-corrected) | Real 2024 | Fake years 2017–21 | Noise SD |
|---|---|---|---|
| RES calendar, March–August against a year earlier | −0.02% | +0.27, −0.19, +0.84, −0.72, +0.57 | 0.62% |
| Summer-matched, June–August against a year earlier | +0.29% | +1.06, −1.02, +1.19, −0.09, +0.40 | 0.90% |

In years with no upgrade, these designs produce "effects" between −1.0% and +1.2%, and a claimed effect of about 1% sits inside that range.

The mechanism is easy to picture. Say the software did nothing. If the nine turbines were level with their neighbours in a normal year, 1% behind in 2023 and level again in 2024, the design would report +1%. It's like an injured footballer scoring more once fit again and crediting new boots. And 2023 does look like a bad patch. Predicting each month from the neighbours, with a model trained on other months, most months come out within ±0.8%. But the nine future TuneUp turbines were −2.0%, −1.3% and −0.9% in May to July 2023, inside RES's baseline, and back at about 0% in 2024. The dip lines up with the end of the AeroUp installs. That's the likely cause, though I can measure the dip without being able to prove why it happened.

TuneUp was applied; the pitch data shows that. Across four reasonable designs, the placebo-corrected estimates are −0.05, −0.02, +0.29 and +1.30%, and each design's own noise is roughly ±1% (90%). I find no evidence of a gain. My best estimate is about 0% (90% CI −1.3 to +1.2%), and gains above about 1.8% would very likely have shown up. RES's +1.1% can't be excluded by the measurement alone. But it rests on a baseline I've shown was depressed, and on a design that swings ±1% by chance. RES's interval (+0.2 to +2.0%) is narrower than the data supports, because it leaves out the uncertainty from choosing the design and baseline.

## 5. Study 3: did the AeroUp roll-out work on the other 20 turbines?

RES only published the T13 trial. Once every turbine has the kit, there's nothing untouched left to compare with. I tried three routes. Two of them, (a) and (b), turn out to be the same measurement, because both compare T13 with its nearest neighbours over the same dates. So there are really two independent lines of evidence.

**(a) T13 as the steady control.** T13 was upgraded in September 2021 and then left alone, so it can serve as the reference for each other turbine. The comparison runs from before that turbine's upgrade (October 2021 to July 2022) to after the roll-out (June 2023 to March 2024). An identical-geometry placebo in 2017–18 against 2019–20 measures drift.

![S3](figures/S3_aeroup_farm.png)

The four turbines within 1 km of T13 (T09, T11, T12, T14) show a drift-corrected uplift of +2.1%, and those within 1.4 km show +1.8%. Further out, the placebos swing by ±2–7%, so those turbines can't be used individually. In the placebo years, the other turbines drifted −1.8% on average relative to T13 with no upgrade at all, so T13 isn't a perfectly steady yardstick for the whole farm.

**(b) The reversal test.** A model of T13 built from its six nearest neighbours, trained before any upgrade, shows T13 2.7% ahead once it alone had the kit. Once the neighbours were upgraded too, the lead shrank to 0.8%. That implies the neighbours gained about 1.9%. Four of those six are the turbines in (a), over the same dates, which is why the two agree.

To see how much to trust that, I ran the identical reversal test in years before any upgrade, with each of the 21 turbines playing T13's role. That gave 41 runs where the truth is zero (`src/07_reversal_null.py`, `results/S3b_reversal_null.md`). The fake "gains" ranged from −4.4% to +3.1% (SD 1.1%), and +1.9% or more came up about 1 run in 14 (p = 0.07). So the 90% interval for the neighbours' gain is roughly 0% to +3.8%. T13's neighbours are among the furthest away, so the full spread applies.

*Correction note:* an earlier version gave +0.2 to +3.6%. That combined a week-resampling error with a drift estimate from only four fake dates, which counted some noise twice and overstated what four points can tell you.

**(c) ERA5 as the reference.** This route doesn't use the turbines as references at all; the models per turbine are trained on 2016–21. After the roll-out, the other turbines rose by only 0.4% relative to ERA5, once T13's drift is removed. But ERA5's own drift is as big as the effect (mean +0.8%, turbine-to-turbine SD 1.4% in a no-upgrade check). Extra wake losses after the roll-out would push it down too. It can't settle anything.

Overall, my best estimate is about +2% for the turbines near T13, with a 90% interval of roughly 0% to +3.8%. That's probably positive, not proven, since the same test produces a value this large by chance about 1 time in 14. The T13 trial gave +3.3% (1.9–4.7%). The intervals overlap, so the data can't say the roll-out did worse. If it did, the possible reasons include differences between trial and production installs, two-phase installs on eight turbines, or position effects. I can't test any of these here.

## 6. Limitations
- **Effect size against noise:** with 9 turbines against 12 and 5.5 months of data, the smallest effect detectable at 80% power is about 1.8%. Turbine-to-turbine noise dominates. The per-turbine SD is about 1.2% for TuneUp turbines and 2.0% for untreated ones, or 1.2% with T18 removed completely.
- **Bootstrap scope:** the week-resampling bootstrap measures time-sampling noise only. The headline intervals include turbine-to-turbine noise (`src/06_honest_uncertainty.py`, `results/S4_uncertainty.md`).
- **No clean, season-matched TuneUp baseline:** spring 2023 was disturbed by AeroUp works. Every design compromises, and I report them all.
- **What the counterfactual assumes:** that nothing else changed differently between test and reference turbines. Placebos test this but can't prove it.
- **Short TuneUp window:** v1.0.0 has only 5.5 months after TuneUp, all spring and summer. A full year would be better.
- **Scope:** energy only, with no loads, availability or economics.

## 7. What I'd do next
1. With longer data, test TuneUp over a full year, including autumn and winter.
2. Run a staggered-adoption event study of the 2022 AeroUp roll-out, comparing turbines fitted weeks apart.
3. Ask RES for an exact TuneUp configuration log, so future users can line their windows up with it.

## Reproducibility
- **Scripts:**
  - `src/03_aeroup_t13.py` (study 1);
  - `src/04_tuneup.py`, `04b`, `04c` and `04d` (study 2);
  - `src/05_aeroup_farm.py` (study 3);
  - `src/06_honest_uncertainty.py` (intervals including turbine-to-turbine noise, plus calibration checks);
  - `src/06b_t18_full_exclusion.py` (TuneUp with T18 removed as unit and reference);
  - `src/07_reversal_null.py` (study 3b in no-upgrade years).

  Each writes Markdown and CSV tables to `results/`.
- **Data citation:** Hill of Towie wind farm open dataset v1.0.0, RES and TRIG, Zenodo, doi:10.5281/zenodo.14870023, CC-BY-4.0.
- **RES benchmark:** Clerc et al. (2025), *Open-source dataset and AEP validation from a real-world case study of turbine upgrades worth 5% AEP*.
