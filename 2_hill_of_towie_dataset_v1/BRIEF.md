# Brief: did the turbine upgrades deliver? Hill of Towie, on the data RES analysed

Freddie · open data (RES/TRIG, CC-BY-4.0), fully reproducible · not connected with RES or TRIG

RES's June 2025 report used version 1.0.0 of the dataset, released on 28 March 2025 with turbine data up to August 2024. I checked RES's claims using that release alone:
- **AeroUp blade kit on trial turbine T13:** it works. I get +3.3%, against RES's +4.3%.
- **AeroUp roll-out to the rest of the farm:** RES didn't publish a figure. I estimate about +2% on the turbines near T13, probably real but not proven.
- **TuneUp pitch software:** I can't find a measurable gain. About 0%, against RES's +1.1%.

Because I used the same data RES had, the disagreement over TuneUp comes down to method.

| Upgrade | RES result | Mine on v1.0.0 (90% interval) |
|---|---|---|
| AeroUp, trial turbine T13 | +4.3% (3.3–5.3) | +3.3% (1.9–4.7) |
| AeroUp roll-out, T13's nearest neighbours | not published | +1.9% (roughly 0 to +3.8), p = 0.07 |
| TuneUp, 9 turbines (Mar–Aug 2024) | +1.1% (0.2–2.0) | −0.05% (−1.27 to +1.17) |

## Why bother

If you're checking someone's published claim, you should use the data they had. This study reads only the v1.0.0 data and stops at 1 September 2024.

Building it caught a small leak. A centred rolling calibration had pulled a few days of September 2024 data into the last two weeks of August. I rebuilt the panel from v1.0.0 data only. It made no real difference to the results, but the leak is closed.

## TuneUp on this window

The effect is −0.05%, with a Welch standard error of 0.70. The smallest effect I could detect with 80% power is about 1.8%, so I'd only pick up a true +1.1% about 43% of the time.

Four designs give −0.05%, −0.02%, +0.29% and +1.30%. The +1.30% is RES's own design, which produces swings of that size in years when nothing was installed.

Dropping the outlier turbine T18 gives +0.37%. Dropping it as a reference as well gives +0.34% (SE 0.53). A rank-based estimate gives +0.23%, and the exact permutation test gives p = 0.52.

## Method

The main tools are:
- a LightGBM counterfactual built from un-upgraded neighbours;
- placebo tests on untouched turbines and at fake dates;
- Welch intervals that include turbine-to-turbine noise;
- an exact permutation test;
- a null distribution for the reversal test.

[Full report](REPORT.md) · [Data and how to reproduce](README.md) · [Code](src/) · [Result tables](results/)
