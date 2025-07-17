"""Daily and weekly operations KPIs per site.

On-time is measured per order against the SLA (in by noon: out on that day's
last truck; later: next day's), attributed to the day the order arrived.
Cycle time is arrival to dispatch. Backlog is every line still in the building
at the end of the day.
"""
from __future__ import annotations

import pandas as pd

from .config import site


def with_stage_times(batches: pd.DataFrame) -> pd.DataFrame:
    b = batches.copy()
    hours = lambda a, c: (b[c] - b[a]).dt.total_seconds() / 3600
    b["wait_pick_h"] = hours("arrived", "picked")
    b["wait_pack_h"] = hours("picked", "packed")
    b["wait_dock_h"] = hours("packed", "dispatched")
    b["cycle_h"] = hours("arrived", "dispatched")
    b["on_time"] = b["dispatched"].notna() & (b["dispatched"] <= b["deadline"])
    b["date"] = b["arrived"].dt.normalize()
    return b


def _weighted_median(values: pd.Series, weights: pd.Series) -> float:
    order = values.sort_values()
    w = weights.loc[order.index].cumsum()
    return float(order[w >= w.iloc[-1] / 2].iloc[0]) if len(order) else float("nan")


def daily(batches: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    b = with_stage_times(batches)
    g = b.groupby(["site", "date"])
    out = pd.DataFrame({
        "orders": g["orders"].sum(),
        "lines": g["lines"].sum(),
        "on_time_orders": g.apply(lambda p: p.loc[p["on_time"], "orders"].sum(), include_groups=False),
        "cycle_h_median": g.apply(lambda p: _weighted_median(p["cycle_h"].dropna(), p["orders"]),
                                  include_groups=False),
    })
    out["on_time_pct"] = out["on_time_orders"] / out["orders"]

    h = hourly.assign(date=hourly["ts"].dt.normalize())
    eod = h[h["ts"].dt.hour == 23].set_index(["site", "date"])
    rates = {s: (site(s).pick_rate, site(s).pack_rate) for s in h["site"].unique()}
    hg = h.groupby(["site", "date"])
    work = pd.DataFrame({
        "picked_lines": hg["picked_lines"].sum(),
        "packed_lines": hg["packed_lines"].sum(),
        "dispatched_lines": hg["dispatched_lines"].sum(),
        "pick_capacity": hg["pick_capacity"].sum(),
        "pack_capacity": hg["pack_capacity"].sum(),
    })
    work["picker_hours"] = work["pick_capacity"] / [rates[s][0] for s in work.index.get_level_values(0)]
    work["packer_hours"] = work["pack_capacity"] / [rates[s][1] for s in work.index.get_level_values(0)]
    work["pick_util"] = work["picked_lines"] / work["pick_capacity"]
    work["pack_util"] = work["packed_lines"] / work["pack_capacity"]
    work["backlog_lines"] = eod["pick_queue"] + eod["pack_queue"] + eod["dock_queue"]
    return out.join(work).reset_index()


def weekly(daily_kpis: pd.DataFrame) -> pd.DataFrame:
    d = daily_kpis.assign(week=daily_kpis["date"].dt.to_period("W-SUN").dt.start_time)
    g = d.groupby(["site", "week"])
    out = g[["orders", "lines", "on_time_orders", "picked_lines", "packed_lines", "pick_capacity",
             "pack_capacity", "picker_hours", "packer_hours"]].sum()
    out["on_time_pct"] = out["on_time_orders"] / out["orders"]
    out["pick_util"] = out["picked_lines"] / out["pick_capacity"]
    out["pack_util"] = out["packed_lines"] / out["pack_capacity"]
    out["lines_per_labour_hour"] = out["picked_lines"] / (out["picker_hours"] + out["packer_hours"])
    out["peak_backlog"] = g["backlog_lines"].max()
    return out.reset_index()


def site_summary(daily_kpis: pd.DataFrame) -> pd.DataFrame:
    g = daily_kpis.groupby("site")
    out = pd.DataFrame({
        "orders": g["orders"].sum(),
        "lines": g["lines"].sum(),
        "on_time_pct": g["on_time_orders"].sum() / g["orders"].sum(),
        "cycle_h_median": g["cycle_h_median"].median(),
        "pick_util": g["picked_lines"].sum() / g["pick_capacity"].sum(),
        "pack_util": g["packed_lines"].sum() / g["pack_capacity"].sum(),
        "lines_per_labour_hour": g["picked_lines"].sum() / (g["picker_hours"].sum() + g["packer_hours"].sum()),
        "days_below_95": g["on_time_pct"].apply(lambda s: int((s < 0.95).sum())),
        "peak_backlog": g["backlog_lines"].max(),
    })
    return out.reset_index()
