# Method

## Simulated network

`wops/simulate.py` runs three warehouses hour by hour for a year. Orders arrive
around the clock (four categories, each with its own lines per order, weekly
pattern, a mid-year bump, a November-December peak and a handful of promotion
days). Picking and packing run 06:00-22:00 on staffed capacity, first in first
out; packed lines leave on trucks at 13:00 and 20:00. Each (site, category,
hour) batch records when its last line cleared each stage.

Staffing follows the usual rule of thumb: tomorrow's headcount = trailing
28-day average lines / (16 h x productivity x target utilisation). Each site's
plan has a known flaw (`wops/config.py`), which the analysis should rediscover:

| Site | Flaw |
|---|---|
| WH-NORTH | weekends staffed at 60% of the weekday plan |
| WH-SOUTH | truck slots fixed at 1,500 + 2,700 lines a day |
| WH-EAST | packing planned at 98% utilisation |

SLA: orders in by 12:00 leave on that day's 20:00 truck, later ones on the next
day's.

## Bottlenecks

Raw waits mix structure (overnight orders wait for the morning shift, packed
orders wait for the next truck) with congestion. Each stage's wait is compared
with the earliest it could have finished, and only the excess counts. A late
order is attributed to the stage where its excess wait was largest.

## Forecasting

Daily lines per site and category, forecast 1-14 days ahead with one pooled
direct model: each row is (series, origin, horizon), features describe the
series up to the origin (28-day level, 7/28 level ratio, last value, last same
weekday, volatility) and the calendar of the target day (weekday, season,
known promotion days). The target is demand relative to the 28-day level.

Backtest: eight weekly origins at the end of the year, training only on rows
whose target day is on or before the origin. Baselines are the last same
weekday and the trailing 28-day mean (what the current staffing rule uses).
A quantile model gives the P90.

## Capacity plan and what-if

The forecast plan sizes headcount from the P90 forecast at 85% utilisation,
including weekends. Because staffing does not consume random numbers in the
simulator, the backtest weeks can be replayed with the forecast plan on exactly
the same orders and compared with the trailing-average rule.

## Limits

- The productivity rates are fixed; real pick rates vary by zone, picker and
  order profile.
- One P90 model across all horizons; its coverage during the peak is below
  target (see the README).
- The truck schedule is not optimised, only checked against forecast volume.
