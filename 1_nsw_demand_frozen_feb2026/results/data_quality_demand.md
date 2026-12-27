# Demand data quality log

- Raw rows: 670,224; first interval end 2010-01-01 00:30:00, last 2026-03-01 00:00:00
- Half-hours: 283,344; incomplete half-hours: 0
- Days: 5,903; days failing completeness check: 0
- Invalid days: 

## Settlement-interval artefact (Oct 2021 onwards)

Daily max of raw 5-minute demand minus daily max of 30-minute averages (MW):

- mean 69.9, median 63.7, 90th pct 109.9, max 522.4
- Using raw 5-minute peaks would therefore inflate post-2021 peaks by this amount on average; all analysis uses 30-minute averages.
