import numpy as np
import pandas as pd
import pytest

from wops.bottlenecks import excess_waits, late_order_causes, stage_delays
from wops.config import SITES
from wops.kpis import daily, site_summary, with_stage_times
from wops.simulate import plan_headcount, simulate


def test_stages_happen_in_order(sim):
    b = sim.batches.dropna(subset=["dispatched"])
    assert (b["picked"] > b["arrived"]).all()
    assert (b["packed"] > b["picked"]).all()
    assert (b["dispatched"] >= b["packed"]).all()


def test_dispatch_only_at_truck_departures(sim):
    hours = sim.batches["dispatched"].dropna().dt.hour.unique()
    assert set(hours) <= {13, 20}


def test_lines_are_conserved(sim):
    h = sim.hourly
    for site, part in h.groupby("site"):
        arrived = part["arrived_lines"].sum()
        last = part.iloc[-1]
        in_building = last["pick_queue"] + last["pack_queue"] + last["dock_queue"]
        assert arrived == pytest.approx(part["dispatched_lines"].sum() + in_building)


def test_no_work_outside_shifts(sim):
    h = sim.hourly
    night = h[h["ts"].dt.hour.isin([0, 1, 2, 3, 4, 5, 22, 23])]
    assert (night["picked_lines"] == 0).all() and (night["packed_lines"] == 0).all()


def test_staffing_override_keeps_demand_identical():
    base = simulate(days=20, seed=1)
    day = pd.Timestamp("2024-01-10")
    alt = simulate(days=20, seed=1, staffing={(s.name, day): (1, 1) for s in SITES})
    pd.testing.assert_frame_equal(base.batches[["site", "arrived", "orders", "lines"]],
                                  alt.batches[["site", "arrived", "orders", "lines"]])
    cap = alt.hourly[(alt.hourly["ts"].dt.normalize() == day) & (alt.hourly["ts"].dt.hour == 10)]
    assert (cap["pick_capacity"] == 60).all()


def test_plan_headcount_scales_with_volume():
    s = SITES[0]
    assert plan_headcount(s, 2000) < plan_headcount(s, 4000)


def test_on_time_matches_deadline(sim):
    b = with_stage_times(sim.batches)
    morning = b[(b["arrived"].dt.hour < 12)]
    assert (morning["deadline"] == morning["arrived"].dt.normalize() + pd.Timedelta(hours=20)).all()


def test_daily_kpis_reconcile(sim):
    d = daily(sim.batches, sim.hourly)
    assert d["orders"].sum() == sim.batches["orders"].sum()
    assert d["on_time_pct"].between(0, 1).all()
    assert (d["pick_util"] <= 1 + 1e-9).all()
    s = site_summary(d)
    assert set(s["site"]) == {x.name for x in SITES}


def test_excess_waits_are_never_negative(sim):
    e = excess_waits(sim.batches)
    assert (e[["pick_excess_h", "pack_excess_h", "dock_excess_h"]] >= 0).all().all()


def test_quiet_order_has_no_excess():
    """A batch that moved at the earliest possible moment has zero excess wait."""
    b = pd.DataFrame([{"site": "X", "category": "home", "orders": 1, "lines": 2,
                       "arrived": pd.Timestamp("2024-01-02 03:00"), "picked": pd.Timestamp("2024-01-02 07:00"),
                       "packed": pd.Timestamp("2024-01-02 08:00"), "dispatched": pd.Timestamp("2024-01-02 13:00"),
                       "deadline": pd.Timestamp("2024-01-02 20:00")}])
    e = excess_waits(b)
    assert e[["pick_excess_h", "pack_excess_h", "dock_excess_h"]].to_numpy().sum() == 0


def test_late_causes_shares_sum_to_one(sim):
    lc = late_order_causes(sim.batches)
    shares = lc[["pick_share", "pack_share", "dock_share"]].sum(axis=1)
    assert np.allclose(shares[lc["late_orders"] > 0], 1.0)
    sd = stage_delays(sim.batches)
    assert np.allclose(sd.groupby("site")["share_of_excess"].sum(), 1.0)
