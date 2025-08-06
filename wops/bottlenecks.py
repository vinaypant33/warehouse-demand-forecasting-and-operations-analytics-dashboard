"""Where the time goes: queueing delay per stage, and the cause of each late order.

Raw waiting time mixes structure with congestion: an order arriving at 02:00
waits for the 06:00 shift, and a packed order waits for the next truck even in
a quiet week. So each wait is measured against the earliest the stage could
have finished, and only the excess counts as queueing:

- pick:  picked - (first staffed hour at or after arrival, + 1 h)
- pack:  packed - (picked + 1 h)
- dock:  dispatched - (first departure at or after packing)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEPARTURES, SHIFTS
from .kpis import with_stage_times

STAGES = ["pick", "pack", "dock"]
STAFFED = sorted(h for hours in SHIFTS.values() for h in hours)


def _next_staffed_end(ts: pd.Series) -> pd.Series:
    hour = ts.dt.hour
    day = ts.dt.normalize()
    first, last = STAFFED[0], STAFFED[-1]
    start = np.where(hour < first, day + pd.Timedelta(hours=first),
                     np.where(hour > last, day + pd.Timedelta(days=1, hours=first), ts))
    return pd.to_datetime(start) + pd.Timedelta(hours=1)


def _next_departure(ts: pd.Series) -> pd.Series:
    day, hour = ts.dt.normalize(), ts.dt.hour
    out = pd.Series(day + pd.Timedelta(days=1, hours=DEPARTURES[0]), index=ts.index)
    for dep in reversed(DEPARTURES):
        out = out.where(hour > dep, day + pd.Timedelta(hours=dep))
    return out


def excess_waits(batches: pd.DataFrame) -> pd.DataFrame:
    b = with_stage_times(batches).dropna(subset=["dispatched"]).copy()
    hours = lambda later, earlier: ((later - earlier).dt.total_seconds() / 3600).clip(lower=0)
    b["pick_excess_h"] = hours(b["picked"], _next_staffed_end(b["arrived"]))
    b["pack_excess_h"] = hours(b["packed"], b["picked"] + pd.Timedelta(hours=1))
    b["dock_excess_h"] = hours(b["dispatched"], _next_departure(b["packed"]))
    return b


def stage_delays(batches: pd.DataFrame) -> pd.DataFrame:
    """Order-weighted mean and P90 excess hours per site and stage."""
    b = excess_waits(batches)
    rows = []
    for site, part in b.groupby("site"):
        w = part["orders"]
        for stage in STAGES:
            col = part[f"{stage}_excess_h"]
            repeated = np.repeat(col.to_numpy(), w.to_numpy())
            rows.append({"site": site, "stage": stage, "mean_excess_h": float(np.average(col, weights=w)),
                         "p90_excess_h": float(np.percentile(repeated, 90)),
                         "orders_delayed_4h": int(w[col >= 4].sum())})
    out = pd.DataFrame(rows)
    out["share_of_excess"] = out["mean_excess_h"] / out.groupby("site")["mean_excess_h"].transform("sum")
    return out


def late_order_causes(batches: pd.DataFrame) -> pd.DataFrame:
    """For every late order, blame the stage with the largest excess wait."""
    b = excess_waits(batches)
    late = b[~b["on_time"]].copy()
    cols = [f"{s}_excess_h" for s in STAGES]
    late["cause"] = np.array(STAGES)[late[cols].to_numpy().argmax(axis=1)]
    out = late.groupby(["site", "cause"])["orders"].sum().unstack(fill_value=0)
    out = out.reindex(columns=STAGES, fill_value=0)
    out["late_orders"] = out.sum(axis=1)
    for s in STAGES:
        out[f"{s}_share"] = out[s] / out["late_orders"]
    return out.reset_index()


def primary_bottleneck(batches: pd.DataFrame) -> dict[str, str]:
    causes = late_order_causes(batches).set_index("site")[STAGES]
    return causes.idxmax(axis=1).to_dict()


def on_time_by_weekday(daily_kpis: pd.DataFrame) -> pd.DataFrame:
    d = daily_kpis.assign(weekday=daily_kpis["date"].dt.day_name().str[:3],
                          dow=daily_kpis["date"].dt.dayofweek)
    g = d.groupby(["site", "dow", "weekday"])
    out = (g["on_time_orders"].sum() / g["orders"].sum()).rename("on_time_pct").reset_index()
    return out.sort_values(["site", "dow"]).drop(columns="dow").reset_index(drop=True)


def pressure_days(daily_kpis: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Days where a stage ran at or above `threshold` utilisation, with that day's on-time rate."""
    d = daily_kpis.copy()
    d["pick_pressure"] = d["pick_util"] >= threshold
    d["pack_pressure"] = d["pack_util"] >= threshold
    g = d.groupby("site")
    return pd.DataFrame({
        "pick_pressure_days": g["pick_pressure"].sum(),
        "pack_pressure_days": g["pack_pressure"].sum(),
        "on_time_when_pressured": g.apply(lambda p: p.loc[p["pick_pressure"] | p["pack_pressure"], "on_time_orders"].sum()
                                          / max(p.loc[p["pick_pressure"] | p["pack_pressure"], "orders"].sum(), 1),
                                          include_groups=False),
        "on_time_otherwise": g.apply(lambda p: p.loc[~(p["pick_pressure"] | p["pack_pressure"]), "on_time_orders"].sum()
                                     / max(p.loc[~(p["pick_pressure"] | p["pack_pressure"]), "orders"].sum(), 1),
                                     include_groups=False),
    }).reset_index()
