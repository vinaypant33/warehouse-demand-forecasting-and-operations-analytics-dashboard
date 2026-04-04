import numpy as np
import pandas as pd
import pytest

from wops.capacity import headcount, labour_plan, truck_check
from wops.demand import FEATURES, make_frame
from wops.forecast import backtest, backtest_origins, forecast_next, leaderboard, wape


def test_frame_uses_only_past_values(series):
    f = make_frame(series, horizon=14)
    assert (f["target_date"] - f["origin"]).dt.days.between(1, 14).all()
    row = f[(f["h"] == 10)].iloc[0]
    s = series.set_index(["site", "category", "date"])["lines"]
    same_dow_day = row["target_date"] - pd.Timedelta(days=14)
    assert same_dow_day <= row["origin"]
    assert row["last_same_dow_ratio"] * row["level_28"] == pytest.approx(s[(row["site"], row["category"], same_dow_day)])


def test_level_is_trailing_28_days(series):
    f = make_frame(series, horizon=1)
    row = f.iloc[100]
    s = series[(series["site"] == row["site"]) & (series["category"] == row["category"])].set_index("date")["lines"]
    window = s[(s.index > row["origin"] - pd.Timedelta(days=28)) & (s.index <= row["origin"])]
    assert row["level_28"] == pytest.approx(window.mean())


def test_frame_has_no_missing_features(series):
    assert not make_frame(series)[FEATURES].isna().any().any()


def test_backtest_trains_only_on_the_past(series):
    origins = backtest_origins(series, weeks=2)
    assert origins[-1] + pd.Timedelta(days=14) == series["date"].max()
    preds = backtest(series, models=["same_weekday_naive", "hist_gbm"], weeks=2)
    assert set(preds["origin"]) == set(origins)
    assert preds["forecast"].notna().all() and (preds["forecast"] >= 0).all()
    board = leaderboard(preds)
    assert list(board["wape"]) == sorted(board["wape"])


def test_wape():
    assert wape([10, 10], [9, 11]) == pytest.approx(0.1)


def test_forecast_next_covers_every_series_and_day(series):
    fc = forecast_next(series, "hist_gbm")
    assert len(fc) == series.groupby(["site", "category"]).ngroups * 14
    assert fc["date"].min() == series["date"].max() + pd.Timedelta(days=1)
    assert (fc["p90"] >= fc["forecast"]).all()


def test_labour_plan_and_trucks():
    site_day = pd.DataFrame({"site": ["WH-SOUTH", "WH-SOUTH"], "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
                             "p90": [2000.0, 9000.0]})
    plan = labour_plan(site_day)
    assert (plan["pickers"] == [headcount("WH-SOUTH", v)[0] for v in site_day["p90"]]).all()
    assert plan.loc[1, "labour_hours"] > plan.loc[0, "labour_hours"]
    trucks = truck_check(site_day)
    assert list(trucks["date"]) == [pd.Timestamp("2025-01-02")]


def test_backtest_quantile_column_feeds_coverage_and_plans(series):
    from wops.capacity import rolling_forecasts
    from wops.forecast import quantile_coverage

    preds = backtest(series, models=["trailing_28d"], weeks=2)
    cov = quantile_coverage(preds)
    assert 0 <= cov["coverage"] <= 1 and cov["rows"] == len(preds)
    rf = rolling_forecasts(preds, "trailing_28d")
    assert (rf["p90"] >= rf["forecast"]).all()
    assert rf.groupby("site")["date"].nunique().eq(14).all()  # two weeks of h = 1..7
