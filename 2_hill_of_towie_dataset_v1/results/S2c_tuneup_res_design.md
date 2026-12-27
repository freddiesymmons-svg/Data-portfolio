# Study 2c - TuneUp with RES's exact design (auto-generated)

RES design: post 14 Mar-31 Aug, pre = same window a year earlier, AeroUp works excluded, zone-specific references. Our estimator: LightGBM counterfactual, long-term weighted.

## Mean of the 9 TuneUp turbines, real year and fake years

|   year |   mean_ml |   mean_binned |   n_turbines |
|-------:|----------:|--------------:|-------------:|
|   2017 |      0.45 |          0.75 |            9 |
|   2018 |     -0.03 |         -3.36 |            8 |
|   2019 |      1.13 |          0.65 |            8 |
|   2020 |      0.04 |         -1.96 |            8 |
|   2021 |      1.47 |          0.13 |            8 |
|   2024 |      3    |          6.37 |            9 |

- Real (2024): **+3.00%** (binned: +6.37%)
- Fake years: mean +0.61%, SD 0.66%, range -0.03 to +1.47%
- Real result in fake-year SD units: +3.60
- Space placebos 2024 (refs vs other refs): mean +1.70%, SD 1.99%, n = 10
- Placebo-corrected 2024 (tests minus refs): +1.30%

## All runs

|   year | zone   | turbine   | role          |   uplift |   binned |   n_pre |   n_post |
|-------:|:-------|:----------|:--------------|---------:|---------:|--------:|---------:|
|   2017 | south  | T02       | test          |     0.37 |     1.83 |   11713 |    12410 |
|   2017 | south  | T03       | test          |     0.23 |     0.44 |   12360 |    12680 |
|   2017 | south  | T06       | test          |     1.22 |    -0.86 |   10138 |    10822 |
|   2017 | south  | T08       | test          |    -0    |     0.8  |   12249 |    12920 |
|   2017 | north  | T09       | test          |     0.17 |     1.27 |   13250 |    13795 |
|   2017 | north  | T13       | test          |     0.98 |     2.33 |   13837 |    14315 |
|   2017 | east   | T16       | test          |     0.25 |     0.91 |    6993 |     3684 |
|   2017 | east   | T20       | test          |     1.05 |     0.43 |   10321 |    10406 |
|   2017 | east   | T21       | test          |    -0.26 |    -0.39 |   10622 |    10686 |
|   2018 | south  | T02       | test          |    -1.42 |    -4.06 |   12410 |     8542 |
|   2018 | south  | T03       | test          |     0.27 |    -2.91 |   12680 |     8951 |
|   2018 | south  | T06       | test          |     0.06 |    -2.41 |   10822 |     8061 |
|   2018 | south  | T08       | test          |     0.11 |    -2.51 |   12920 |     8466 |
|   2018 | north  | T09       | test          |     1.28 |    -1.35 |   13795 |    11168 |
|   2018 | north  | T13       | test          |    -2.4  |    -5.78 |   14315 |    12018 |
|   2018 | east   | T16       | test          |   nan    |   nan    |    3684 |     1708 |
|   2018 | east   | T20       | test          |     0.57 |    -4.43 |   10406 |     8344 |
|   2018 | east   | T21       | test          |     1.29 |    -3.45 |   10686 |     8408 |
|   2019 | south  | T02       | test          |    -0.03 |     0.09 |    8542 |    11540 |
|   2019 | south  | T03       | test          |     0.9  |    -0.46 |    8951 |    11716 |
|   2019 | south  | T06       | test          |     1.27 |     1.13 |    8061 |    10102 |
|   2019 | south  | T08       | test          |    -1    |    -0.95 |    8466 |    11541 |
|   2019 | north  | T09       | test          |     0.58 |     1.81 |   11168 |    14544 |
|   2019 | north  | T13       | test          |     2.47 |     2.03 |   12018 |    14741 |
|   2019 | east   | T16       | test          |   nan    |   nan    |    1708 |     3065 |
|   2019 | east   | T20       | test          |     1.63 |     1.81 |    8344 |    10630 |
|   2019 | east   | T21       | test          |     3.2  |    -0.22 |    8408 |    10543 |
|   2020 | south  | T02       | test          |    -0.75 |    -0.72 |   11540 |    11193 |
|   2020 | south  | T03       | test          |     0.24 |     1.22 |   11716 |    11401 |
|   2020 | south  | T06       | test          |     0.1  |    -0.41 |   10102 |    10275 |
|   2020 | south  | T08       | test          |     0.94 |     1.37 |   11541 |    11420 |
|   2020 | north  | T09       | test          |     0.9  |    -3.41 |   14544 |    13391 |
|   2020 | north  | T13       | test          |    -0.53 |    -4    |   14741 |    13410 |
|   2020 | east   | T16       | test          |   nan    |   nan    |    3065 |     1311 |
|   2020 | east   | T20       | test          |    -0.76 |    -6.05 |   10630 |     4878 |
|   2020 | east   | T21       | test          |     0.17 |    -3.68 |   10543 |     4944 |
|   2021 | south  | T02       | test          |     0.6  |     0.94 |   11193 |     9677 |
|   2021 | south  | T03       | test          |    -0.16 |    -2.26 |   11401 |     9200 |
|   2021 | south  | T06       | test          |     2.85 |     2.22 |   10275 |     8361 |
|   2021 | south  | T08       | test          |     0.61 |     0.04 |   11420 |     9922 |
|   2021 | north  | T09       | test          |     0.17 |    -2.33 |   13391 |    11444 |
|   2021 | north  | T13       | test          |     1    |    -0.99 |   13410 |    11698 |
|   2021 | east   | T16       | test          |   nan    |   nan    |    1311 |     2983 |
|   2021 | east   | T20       | test          |     1.09 |     0.56 |    4878 |     5128 |
|   2021 | east   | T21       | test          |     5.59 |     2.89 |    4944 |     8277 |
|   2024 | south  | T02       | test          |     2.07 |     4.69 |    5762 |    12014 |
|   2024 | south  | T03       | test          |     2.84 |     9.1  |    6063 |    12548 |
|   2024 | south  | T06       | test          |     5.46 |    10.28 |    5244 |    11621 |
|   2024 | south  | T08       | test          |    -0.69 |     3.82 |    5914 |    12561 |
|   2024 | south  | T01       | ref (placebo) |     0.55 |     5.71 |    6227 |    12954 |
|   2024 | south  | T04       | ref (placebo) |    -1.78 |     5.48 |    6227 |    12804 |
|   2024 | south  | T05       | ref (placebo) |     3.1  |     6.48 |    6224 |    12945 |
|   2024 | south  | T07       | ref (placebo) |     2.76 |     9.35 |    6227 |    12947 |
|   2024 | north  | T09       | test          |     1.63 |     8.02 |    6811 |    14159 |
|   2024 | north  | T13       | test          |     2.9  |     7.06 |    6786 |    14438 |
|   2024 | north  | T11       | ref (placebo) |     1.59 |     9.26 |    6585 |    14240 |
|   2024 | north  | T12       | ref (placebo) |    -0.21 |     0.87 |    7207 |    14699 |
|   2024 | north  | T14       | ref (placebo) |     2.49 |     2.08 |    7209 |    14701 |
|   2024 | east   | T16       | test          |     4.31 |     3.33 |    3190 |     4695 |
|   2024 | east   | T20       | test          |     4.65 |     6.93 |    6574 |    10359 |
|   2024 | east   | T21       | test          |     3.85 |     4.14 |    8552 |     7556 |
|   2024 | east   | T17       | ref (placebo) |     0.46 |     1.6  |    6578 |     6746 |
|   2024 | east   | T18       | ref (placebo) |     5.17 |     8.09 |    9043 |    10773 |
|   2024 | east   | T19       | ref (placebo) |     2.88 |     0.69 |    7457 |     9783 |