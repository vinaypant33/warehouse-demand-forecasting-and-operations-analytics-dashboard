"""Hour-by-hour flow simulation of each warehouse: arrive -> pick -> pack -> dispatch.

Orders arrive around the clock in batches (one batch per site, category and
hour). Picking and packing run on shift capacity, first in first out, and
packed lines leave on the next truck with room. Every batch records when its
last line cleared each stage, which gives dwell times, on-time dispatch
against the SLA, and end-of-hour queue lengths for the bottleneck analysis.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

import math

from .config import (CATEGORIES, DEPARTURES, PLAN_WINDOW_DAYS, SHIFT_HOURS, SHIFTS, SITES,
                     SLA_CUTOFF_HOUR, Site)

HOURLY_PROFILE = np.array([1, .6, .4, .3, .3, .5, 1, 2, 3, 4, 4.5, 4.6, 4.4, 4.2, 4, 3.8, 3.6,
                           3.5, 3.6, 3.8, 3.6, 3, 2.2, 1.5])
HOURLY_PROFILE = HOURLY_PROFILE / HOURLY_PROFILE.sum()
WEEKDAY = np.array([1.18, 1.05, 1.0, 0.98, 1.02, 0.82, 0.75])
PEAK_DAYS = ["2024-03-29", "2024-07-15", "2024-07-16", "2024-10-25", "2024-11-29", "2024-12-02"]


@dataclass
class Result:
    batches: pd.DataFrame   # one row per (site, category, arrival hour)
    hourly: pd.DataFrame    # one row per (site, hour)


def daily_demand(days: pd.DatetimeIndex, rng: np.random.Generator) -> dict[tuple[str, str], np.ndarray]:
    t = np.arange(len(days))
    doy = days.dayofyear.to_numpy()
    season = 1 + 0.12 * np.sin(2 * np.pi * (doy - 80) / 366) + 0.45 * np.exp(-((doy - 335) / 18.0) ** 2)
    peak = np.where(days.isin(pd.to_datetime(PEAK_DAYS)), 1.9, 1.0)
    out = {}
    for s in SITES:
        for cat, (base, _) in CATEGORIES.items():
            trend = 1 + rng.normal(0.0006, 0.0002) * t
            cat_season = season if cat != "grocery" else 1 + 0.4 * (season - 1)
            mean = base * s.scale * WEEKDAY[days.dayofweek] * cat_season * peak * trend
            out[(s.name, cat)] = rng.poisson(mean * rng.lognormal(0, 0.08, len(days)))
    return out


def plan_headcount(s: Site, expected_lines: float) -> tuple[int, int]:
    """Pickers and packers per staffed hour for a day with `expected_lines` of work."""
    pickers = math.ceil(expected_lines / (SHIFT_HOURS * s.pick_rate * s.pick_util_target))
    packers = math.ceil(expected_lines / (SHIFT_HOURS * s.pack_rate * s.pack_util_target))
    return pickers, packers


def _capacity(s: Site, hour: int, weekend: bool, pickers: int, packers: int) -> tuple[float, float]:
    if not any(hour in hours for hours in SHIFTS.values()):
        return 0.0, 0.0
    f = s.weekend_staffing if weekend else 1.0
    return round(pickers * f) * s.pick_rate, round(packers * f) * s.pack_rate


def _deadline(arrival: pd.Timestamp) -> pd.Timestamp:
    day = arrival.normalize()
    if arrival.hour >= SLA_CUTOFF_HOUR:
        day += pd.Timedelta(days=1)
    return day + pd.Timedelta(hours=DEPARTURES[-1])


def _advance(queue: deque, capacity: float, now, stage: str, nxt: deque | None) -> float:
    """Move up to `capacity` lines from the head of `queue`; returns lines moved."""
    moved = 0.0
    while queue and capacity > 1e-9:
        batch = queue[0]
        take = min(batch["_left"], capacity)
        batch["_left"] -= take
        capacity -= take
        moved += take
        if batch["_left"] <= 1e-9:
            queue.popleft()
            batch[stage] = now
            if nxt is not None:
                batch["_left"] = batch["lines"]
                nxt.append(batch)
    return moved


def simulate(start: str = "2024-01-01", days: int = 366, seed: int = 8,
             staffing: dict | None = None) -> Result:
    """Run the network. `staffing` maps (site, date) to (pickers, packers) per staffed
    hour and overrides the trailing-average rule for those days (weekend cuts too).
    Staffing does not draw random numbers, so demand is identical across scenarios."""
    rng = np.random.default_rng(seed)
    day_index = pd.date_range(start, periods=days, freq="D")
    demand = daily_demand(day_index, rng)
    batches, hourly = [], []

    for s in SITES:
        pick_q, pack_q, dock_q = deque(), deque(), deque()
        lpo = {cat: v[1] for cat, v in CATEGORIES.items()}
        # before there is history, the plan uses the first week's expected volume
        history = [float(np.mean([sum(demand[(s.name, c)][k] * lpo[c] for c in CATEGORIES)
                                  for k in range(7)]))]
        for d, day in enumerate(day_index):
            weekend = day.dayofweek >= 5
            expected = float(np.mean(history[-PLAN_WINDOW_DAYS:]))
            pickers, packers = plan_headcount(s, expected)
            override = (staffing or {}).get((s.name, day))
            if override:
                pickers, packers = override
            day_lines = 0
            hours_orders = {cat: rng.multinomial(demand[(s.name, cat)][d], HOURLY_PROFILE)
                            for cat in CATEGORIES}
            for h in range(24):
                now = day + pd.Timedelta(hours=h)
                arrived = 0
                for cat, (_, lpo) in CATEGORIES.items():
                    n = int(hours_orders[cat][h])
                    if n == 0:
                        continue
                    lines = int(rng.poisson(n * lpo)) or n
                    batch = {"site": s.name, "category": cat, "arrived": now, "orders": n, "lines": lines,
                             "deadline": _deadline(now), "_left": float(lines)}
                    pick_q.append(batch)
                    batches.append(batch)
                    arrived += lines
                day_lines += arrived
                pick_cap, pack_cap = _capacity(s, h, weekend and not override, pickers, packers)
                # trucks leave at the start of the hour with what was packed before it;
                # picking and packing finish at the end of the hour
                shipped = 0.0
                if h in DEPARTURES:
                    shipped = _advance(dock_q, s.truck_capacity[h], now, "dispatched", None)
                done = now + pd.Timedelta(hours=1)
                packed = _advance(pack_q, pack_cap, done, "packed", dock_q)
                picked = _advance(pick_q, pick_cap, done, "picked", pack_q)
                hourly.append({
                    "site": s.name, "ts": now, "arrived_lines": arrived, "picked_lines": picked,
                    "packed_lines": packed, "dispatched_lines": shipped,
                    # lines already done on a half-finished batch wait for the next stage
                    "pick_queue": sum(b["_left"] for b in pick_q),
                    "pack_queue": sum(b["_left"] for b in pack_q) + sum(b["lines"] - b["_left"] for b in pick_q),
                    "dock_queue": sum(b["_left"] for b in dock_q) + sum(b["lines"] - b["_left"] for b in pack_q),
                    "pick_capacity": pick_cap, "pack_capacity": pack_cap,
                })
            if d == 0:
                history = []
            history.append(day_lines)

    b = pd.DataFrame(batches).drop(columns="_left")
    for col in ("picked", "packed", "dispatched"):
        if col not in b:
            b[col] = pd.NaT
    return Result(b, pd.DataFrame(hourly))
