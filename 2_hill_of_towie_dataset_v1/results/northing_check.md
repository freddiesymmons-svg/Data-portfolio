# Northing calibration check (ours vs RES published corrections, 2019-2023)

Common offset between ERA5-north and RES-north: -1.5 deg (expected: ERA5 direction at 100 m vs hub height, plus reanalysis bias).

After removing that common offset, weekly disagreement per turbine (deg):

| turbine   |   median_abs |   p90_abs |   n_weeks |
|:----------|-------------:|----------:|----------:|
| T01       |          1.8 |       4.2 |       413 |
| T02       |          2   |       5.1 |       410 |
| T03       |          1.6 |       3.6 |       412 |
| T04       |          1.7 |       4.4 |       412 |
| T05       |          1.9 |       4.8 |       412 |
| T06       |          2   |       5.7 |       382 |
| T07       |          1.7 |       3.8 |       411 |
| T08       |          1.9 |       4.6 |       412 |
| T09       |          1.9 |       4.5 |       411 |
| T10       |          1.8 |       4.5 |       413 |
| T11       |          1.8 |       4.8 |       410 |
| T12       |          1.8 |       4.2 |       411 |
| T13       |          2.3 |       5.1 |       412 |
| T14       |          2   |       4.7 |       411 |
| T15       |          2.1 |       5.7 |       408 |
| T16       |          2.7 |       8.4 |       357 |
| T17       |          1.6 |       4.5 |       398 |
| T18       |          2.1 |       4.9 |       410 |
| T19       |          1.7 |       3.6 |       413 |
| T20       |          1.3 |       3   |       407 |
| T21       |          1.6 |       3.7 |       415 |

Overall median |disagreement| = 1.8 deg; 90th percentile = 4.6 deg
