"""Warehouse network used by the simulator and the planners.

Staffing at every site follows the same rule of thumb a shift manager would
use: headcount for the coming day = trailing 28-day average workload divided by
productivity and a target utilisation. Each site's plan has a flaw for the
analytics to find: WH-NORTH runs weekends at 60% headcount, WH-SOUTH has fixed
truck slots that do not grow with volume, and WH-EAST plans packing at 98%
utilisation, leaving no slack.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CATEGORIES = {
    # base orders/day at a 1.0 site, lines per order
    "apparel": (520, 2.6),
    "electronics": (180, 1.4),
    "home": (260, 1.9),
    "grocery": (380, 4.2),
}

SHIFTS = {"early": range(6, 14), "late": range(14, 22)}
SHIFT_HOURS = 16
SLA_CUTOFF_HOUR = 12   # orders in by noon leave on the same day's last truck
DEPARTURES = (13, 20)  # truck departure hours
PLAN_WINDOW_DAYS = 28


@dataclass
class Site:
    name: str
    scale: float                       # demand multiplier
    pick_rate: float = 60.0            # lines per picker-hour
    pack_rate: float = 48.0            # lines per packer-hour
    pick_util_target: float = 0.85     # planned utilisation when sizing headcount
    pack_util_target: float = 0.85
    weekend_staffing: float = 1.0      # share of planned headcount on Sat/Sun
    truck_capacity: dict = field(default_factory=lambda: {13: 50_000, 20: 50_000})  # lines per departure


SITES = [
    Site("WH-NORTH", 1.00, weekend_staffing=0.6),
    Site("WH-SOUTH", 0.75, truck_capacity={13: 1500, 20: 2700}),
    Site("WH-EAST", 0.55, pack_rate=52.0, pack_util_target=0.98),
]


def site(name: str) -> Site:
    for s in SITES:
        if s.name == name:
            return s
    raise KeyError(name)
