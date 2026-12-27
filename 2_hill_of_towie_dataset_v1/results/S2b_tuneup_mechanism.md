# Study 2b - TuneUp mechanism and monthly effect (auto-generated)

## Pitch angle at 600-1400 kW: median shift after 14 Mar 2024 (deg)

| turbine   | group     |   shift_deg |
|:----------|:----------|------------:|
| T02       | TuneUp    |      -0.545 |
| T03       | TuneUp    |      -0.564 |
| T06       | TuneUp    |      -0.55  |
| T08       | TuneUp    |      -0.524 |
| T09       | TuneUp    |      -0.554 |
| T13       | TuneUp    |      -0.503 |
| T16       | TuneUp    |      -0.577 |
| T20       | TuneUp    |      -0.576 |
| T21       | TuneUp    |      -0.514 |
| T01       | untreated |       0.015 |
| T04       | untreated |      -0     |
| T05       | untreated |      -0.011 |
| T07       | untreated |       0     |
| T10       | untreated |      -0.05  |
| T11       | untreated |       0.001 |
| T12       | untreated |      -0     |
| T14       | untreated |       0.001 |
| T15       | untreated |      -0.001 |
| T17       | untreated |      -0.001 |
| T18       | untreated |       0.006 |
| T19       | untreated |       0.002 |

- Mean shift: TuneUp -0.545 deg, untreated -0.003 deg

## Median pitch by calendar year (deg)

|    y |   TuneUp |   untreated |
|-----:|---------:|------------:|
| 2022 |   -0.976 |      -0.96  |
| 2023 |   -0.983 |      -0.952 |
| 2024 |   -1.373 |      -0.952 |

## Monthly placebo-corrected effect (%)

| index   |   TuneUp |   placebo |   effect |     se |
|:--------|---------:|----------:|---------:|-------:|
| 2023-05 |    -2.01 |    nan    |   nan    | nan    |
| 2023-06 |    -1.32 |     -0.16 |    -1.16 |   1.54 |
| 2023-07 |    -0.87 |     -0.43 |    -0.43 |   0.73 |
| 2023-08 |    -0.11 |     -0.29 |     0.18 |   0.98 |
| 2023-09 |     0.03 |     -0    |     0.03 |   0.58 |
| 2023-10 |    -0.11 |      1.16 |    -1.27 |   0.59 |
| 2023-11 |     0.96 |      0.02 |     0.94 |   1.49 |
| 2023-12 |     0.49 |     -0.16 |     0.64 |   0.45 |
| 2024-01 |     0.64 |      0.23 |     0.41 |   0.85 |
| 2024-02 |     0.28 |      0.13 |     0.15 |   0.44 |
| 2024-03 |     0.11 |      0.32 |    -0.21 |   0.73 |
| 2024-04 |     0.68 |      0.52 |     0.15 |   0.77 |
| 2024-05 |     0.16 |      0.41 |    -0.25 |   1.64 |
| 2024-06 |    -0.19 |      0.11 |    -0.3  |   0.94 |
| 2024-07 |    -0.02 |      0.32 |    -0.34 |   0.82 |
| 2024-08 |     0.02 |     -0.1  |     0.12 |   0.59 |

- Pre-period months: mean effect -0.06% (SD 0.76)
- ON (Apr-Aug 2024): -0.12%
- Spring/early summer 2023 (inside RES's baseline window, outside ours) - TuneUp-group and placebo-group performance vs model (%): 2023-05: TuneUp -2.01, placebo +nan; 2023-06: TuneUp -1.32, placebo -0.16; 2023-07: TuneUp -0.87, placebo -0.43

## Permutation test (random relabelling of which 9 of 21 turbines were 'treated', 100k draws)

| estimate | effect (%) | one-sided p | Welch 90% CI | smallest effect detectable (perm. 95th pct) |
|---|---|---|---|---|
| uplift_lt | -0.05 | 0.52 | -1.21 to +1.11 | +1.22 |
| binned_lt | +0.02 | 0.49 | -1.59 to +1.63 | +1.61 |
| naive_own_anemo | -0.18 | 0.62 | -1.19 to +0.83 | +1.02 |