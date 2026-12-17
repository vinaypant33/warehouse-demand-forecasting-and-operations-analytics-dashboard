# Warehouse Demand Forecasting & Operations Analytics Dashboard

A warehouse analytics workflow on a simulated three-site network: an
hour-by-hour flow simulation produces a year of order and shipment history,
the analysis turns it into operations KPIs, finds each site's bottleneck,
forecasts daily demand 1-14 days ahead, converts the forecast into a labour
plan, and replays the simulator to measure what that plan would have changed.
Everything ends up in one static HTML dashboard (inline CSS and SVG, CSS-only
tabs, no JavaScript or external files) plus CSV extracts.

**My role:** Data Scientist / ML Engineer

## What it does

- **Flow simulation** (`wops/simulate.py`): orders arrive around the clock in
  four categories, are picked and packed on shift capacity (first in, first
  out) and leave on 13:00 and 20:00 trucks. Staffing follows a trailing
  28-day-average rule, and each site's plan has a known flaw for the analysis to
  find (see [`docs/method.md`](docs/method.md)).
- **Operations KPIs**: orders, lines, on-time dispatch against the SLA, median
  cycle time, pick and pack utilisation, lines per labour hour and end-of-day
  backlog, per site per day and week.
- **Bottlenecks**: queueing beyond the structural minimum at each stage (pick,
  pack, dock) and, for every late order, the stage that held it up longest.
- **Demand forecasting**: one pooled, direct multi-horizon model for 12
  site-category series, with features known at the forecast origin only;
  compared with the last-same-weekday and trailing-average baselines in a
  weekly-origin backtest; a quantile model gives the P90.
- **Capacity planning**: pickers and packers per staffed hour from the P90
  forecast, a truck-capacity check, and a what-if replay of the backtest weeks
  on exactly the same orders.

## Run it

Python 3.9+ with numpy, pandas, scikit-learn and xgboost (pytest for tests).

```bash
python -m wops run --out out              # full year, 8 backtest weeks
python -m wops run --days 150 --weeks 2   # quick version
python -m wops simulate --out out         # raw batches.csv and hourly.csv
python -m pytest -q
```

`out/` gets `dashboard.html` (tabs: Overview, Bottlenecks, Forecast, Capacity
plan), `daily_kpis.csv`, `forecast_leaderboard.csv`, `forecast_next_14d.csv`,
`labour_plan_next_14d.csv` and `what_if.csv`. The full run took about four
minutes on a busy laptop; most of it is the backtest and the two simulator
replays.

## Layout

```
wops/config.py        sites, staffing rule parameters, shifts, SLA, trucks
wops/simulate.py      hour-by-hour flow simulation
wops/kpis.py          daily/weekly KPIs and site scorecard
wops/bottlenecks.py   excess waits, late-order causes, pressure days
wops/demand.py        daily series and the direct multi-horizon frame
wops/forecast.py      baselines, HistGBM, XGBoost, P90 model, backtest
wops/capacity.py      labour plan, truck check, what-if replay
wops/pipeline.py      runs everything once
wops/svg.py           charts
wops/report.py        the HTML dashboard
docs/method.md        method and limits
tests/                pytest suite (19 tests)
```

## Results on the simulated year (seed 8)

1,273,017 orders over 2024. On-time dispatch 93.8% overall: WH-EAST 97.2%,
WH-SOUTH 95.5%, WH-NORTH 90.6%.

**Bottlenecks.** The attribution found the flaw planted at each site:

| Site | Planted flaw | Stage blamed for most late orders |
|---|---|---|
| WH-NORTH | weekends at 60% headcount | pick (73% of 51,329 late orders) |
| WH-SOUTH | fixed truck slots | dock (64% of 18,234) |
| WH-EAST | packing planned at 98% utilisation | pack (74% of 8,589) |

**Forecast backtest** (8 weekly origins from late October, 1-14 days ahead,
daily lines per site and category):

| Model | WAPE | WAPE 1-7 d | WAPE 8-14 d | Bias |
|---|---|---|---|---|
| XGBoost | **0.139** | 0.114 | 0.165 | +2.5% |
| HistGBM | 0.143 | 0.119 | 0.167 | +1.4% |
| Last same weekday | 0.222 | 0.208 | 0.235 | +0.3% |
| Trailing 28-day mean | 0.224 | 0.211 | 0.236 | -4.1% |

XGBoost cuts the error of the trailing average that drives today's staffing by
38%. The P90 forecast is under-dispersed: actual demand stayed under it on 76%
of backtest series-days rather than 90%, because the backtest weeks are the
peak season and the model learned its spread from quieter months.

**What-if.** Replaying 30 Oct to 24 Dec with headcount set from each week's P90
forecast at 85% planned utilisation:

| | Trailing 28-day rule | Forecast P90 plan |
|---|---|---|
| On-time dispatch | 75.2% | **94.9%** |
| Labour hours | 27,152 | 33,552 (+24%) |

WH-NORTH and WH-EAST reach 100% on-time. WH-SOUTH only moves from 80.5% to
84.3%: more staff cannot fix a truck limit, and the dashboard flags the days in
the next fortnight (6 and 13 January) when forecast volume exceeds the truck
slots.

These are results on a simulator built for this project, not measurements
from a real warehouse.

## Next steps

- Calibrate the P90 with recent backtest errors (conformal adjustment) so it
  holds its coverage through the peak
- Optimise the shift split and truck schedule instead of only checking them
- Feed real WMS scan events into `kpis.py` and `bottlenecks.py` in place of
  the simulator
