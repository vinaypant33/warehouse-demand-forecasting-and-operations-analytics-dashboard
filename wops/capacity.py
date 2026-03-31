"""Turn demand forecasts into a labour plan, and test that plan in the simulator.

The current rule sizes tomorrow's headcount from the trailing 28-day average.
The forecast-driven plan sizes it from the P90 forecast for that day, so peaks
and Mondays are staffed before they arrive. Because staffing does not change
the simulated demand, both plans can be replayed on exactly the same orders.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import SHIFT_HOURS, site
from .kpis import daily
from .simulate import simulate

PLAN_UTIL = 0.85


def headcount(site_name: str, lines: float, util: float = PLAN_UTIL) -> tuple[int, int]:
    s = site(site_name)
    return (math.ceil(lines / (SHIFT_HOURS * s.pick_rate * util)),
            math.ceil(lines / (SHIFT_HOURS * s.pack_rate * util)))


def labour_plan(site_day_lines: pd.DataFrame, column: str = "p90", util: float = PLAN_UTIL) -> pd.DataFrame:
    """Pickers and packers per staffed hour, and labour hours, for each site-day."""
    out = site_day_lines.copy()
    heads = [headcount(s, v, util) for s, v in zip(out["site"], out[column])]
    out["pickers"] = [h[0] for h in heads]
    out["packers"] = [h[1] for h in heads]
    out["labour_hours"] = (out["pickers"] + out["packers"]) * SHIFT_HOURS
    return out


def truck_check(site_day_lines: pd.DataFrame, column: str = "p90") -> pd.DataFrame:
    """Days where forecast volume exceeds the site's daily truck capacity."""
    rows = []
    for _, r in site_day_lines.iterrows():
        cap = sum(site(r["site"]).truck_capacity.values())
        if r[column] > cap:
            rows.append({"site": r["site"], "date": r["date"], "lines": r[column], "truck_capacity": cap})
    return pd.DataFrame(rows, columns=["site", "date", "lines", "truck_capacity"])


def rolling_forecasts(preds: pd.DataFrame, model_name: str = "xgboost") -> pd.DataFrame:
    """Day-ahead to week-ahead forecasts as a planner would have had them: each week is
    taken from the backtest origin just before it (h = 1..7), so every model was trained
    only on the past. Returns lines per site and day."""
    p = preds[(preds["model"] == model_name) & (preds["h"] <= 7)].copy()
    p["p90"] = np.maximum(p["p90"], p["forecast"])
    p = p.rename(columns={"target_date": "date"})
    return p.groupby(["site", "date"])[["y", "forecast", "p90"]].sum().reset_index()


def what_if(site_day: pd.DataFrame, seed: int = 8, column: str = "p90") -> dict:
    """Replay the year with forecast-driven staffing on the forecast days and compare."""
    plan = labour_plan(site_day, column)
    staffing = {(r.site, r.date): (r.pickers, r.packers) for r in plan.itertuples()}
    base = simulate(seed=seed)
    alt = simulate(seed=seed, staffing=staffing)
    days = set(plan["date"])
    rows = []
    for name, res in (("trailing_28d_rule", base), ("forecast_p90_plan", alt)):
        d = daily(res.batches, res.hourly)
        d = d[d["date"].isin(days)]
        for s, part in d.groupby("site"):
            rows.append({"plan": name, "site": s, "orders": int(part["orders"].sum()),
                         "on_time_pct": part["on_time_orders"].sum() / part["orders"].sum(),
                         "labour_hours": float((part["picker_hours"] + part["packer_hours"]).sum()),
                         "peak_backlog": float(part["backlog_lines"].max())})
    table = pd.DataFrame(rows)
    totals = table.groupby("plan").apply(lambda p: pd.Series({
        "on_time_pct": (p["on_time_pct"] * p["orders"]).sum() / p["orders"].sum(),
        "labour_hours": p["labour_hours"].sum()}), include_groups=False)
    return {"by_site": table, "totals": totals.reset_index(), "plan": plan,
            "first_day": min(days), "last_day": max(days)}
