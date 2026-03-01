"""Run the whole analysis once and collect what the dashboard needs."""
from __future__ import annotations

import logging
import time

from .bottlenecks import late_order_causes, on_time_by_weekday, pressure_days, primary_bottleneck, stage_delays
from .capacity import labour_plan, rolling_forecasts, truck_check, what_if
from .demand import daily_lines
from .forecast import backtest, forecast_next, leaderboard, quantile_coverage
from .kpis import daily, site_summary, weekly
from .simulate import simulate

log = logging.getLogger("wops")


def run(seed: int = 8, days: int = 366, backtest_weeks: int = 8) -> dict:
    t0 = time.perf_counter()
    sim = simulate(seed=seed, days=days)
    log.info("simulated %d batches in %.1fs", len(sim.batches), time.perf_counter() - t0)

    d = daily(sim.batches, sim.hourly)
    series = daily_lines(sim.batches)

    preds = backtest(series, weeks=backtest_weeks)
    board = leaderboard(preds)
    best = board.loc[0, "model"]
    log.info("backtest done, best model %s", best)

    nxt = forecast_next(series, best)
    site_next = nxt.groupby(["site", "date"])[["forecast", "p90"]].sum().reset_index()
    rolling = rolling_forecasts(series, backtest_weeks, best)
    scenario = what_if(rolling, seed=seed)
    log.info("finished in %.1fs", time.perf_counter() - t0)

    return {
        "seed": seed,
        "first_day": d["date"].min(), "last_day": d["date"].max(),
        "daily": d, "weekly": weekly(d), "summary": site_summary(d),
        "stage_delays": stage_delays(sim.batches), "late_causes": late_order_causes(sim.batches),
        "bottleneck": primary_bottleneck(sim.batches), "weekday": on_time_by_weekday(d),
        "pressure": pressure_days(d),
        "series": series, "backtest": preds, "leaderboard": board, "best_model": best,
        "coverage": quantile_coverage(series, weeks=backtest_weeks),
        "next": nxt, "site_next": site_next, "next_plan": labour_plan(site_next),
        "next_trucks": truck_check(site_next),
        "what_if": scenario,
    }
