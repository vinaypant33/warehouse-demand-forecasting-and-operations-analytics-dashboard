"""Daily demand series and the training frame for direct multi-horizon forecasts.

One pooled model covers every site, category and horizon (1-14 days ahead).
Each row is (series, forecast origin t, horizon h): features describe the
series up to t and the calendar of the target day t+h, and the target is the
demand on t+h relative to the 28-day level at t, so busy and quiet series
share one scale. Nothing after t is used, whatever the horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import PEAK_DAYS

HORIZON = 14
KEYS = ["site", "category"]
FEATURES = ["h", "dow", "month", "doy_sin", "doy_cos", "is_peak", "level_ratio_7_28",
            "last_same_dow_ratio", "last_value_ratio", "volatility_28", "site_code", "category_code"]


def daily_lines(batches: pd.DataFrame) -> pd.DataFrame:
    """Lines (the unit labour is planned in) per site, category and day."""
    d = batches.assign(date=batches["arrived"].dt.normalize())
    out = d.groupby(KEYS + ["date"])[["orders", "lines"]].sum().reset_index()
    return out.sort_values(KEYS + ["date"]).reset_index(drop=True)


def _calendar(dates: pd.Series) -> pd.DataFrame:
    doy = dates.dt.dayofyear
    return pd.DataFrame({
        "dow": dates.dt.dayofweek.to_numpy(),
        "month": dates.dt.month.to_numpy(),
        "doy_sin": np.sin(2 * np.pi * doy / 366).to_numpy(),
        "doy_cos": np.cos(2 * np.pi * doy / 366).to_numpy(),
        "is_peak": dates.isin(pd.to_datetime(PEAK_DAYS)).astype(int).to_numpy(),
    }, index=dates.index)


def origin_state(series: pd.DataFrame, target: str = "lines") -> pd.DataFrame:
    """Per (series, day t): the level and shape statistics known at the end of t."""
    s = series.sort_values(KEYS + ["date"]).copy()
    g = s.groupby(KEYS, sort=False)[target]
    s["level_28"] = g.transform(lambda x: x.rolling(28, min_periods=28).mean())
    s["level_7"] = g.transform(lambda x: x.rolling(7, min_periods=7).mean())
    s["volatility_28"] = g.transform(lambda x: x.rolling(28, min_periods=28).std()) / s["level_28"]
    s["level_ratio_7_28"] = s["level_7"] / s["level_28"]
    s["last_value_ratio"] = s[target] / s["level_28"]
    return s


def make_frame(series: pd.DataFrame, origins: list[pd.Timestamp] | None = None, horizon: int = HORIZON,
               target: str = "lines", categories: dict | None = None) -> pd.DataFrame:
    """Rows for every origin x horizon. `y_ratio` is NaN where the target day is beyond the data."""
    state = origin_state(series, target)
    state = state.dropna(subset=["level_28"])
    if origins is not None:
        state = state[state["date"].isin(origins)]
    values = series.set_index(KEYS + ["date"])[target]
    categories = categories or {k: sorted(series[k].unique()) for k in KEYS}

    frames = []
    for h in range(1, horizon + 1):
        f = state[KEYS + ["date", "level_28", "level_ratio_7_28", "last_value_ratio", "volatility_28"]].copy()
        f = f.rename(columns={"date": "origin"})
        f["h"] = h
        f["target_date"] = f["origin"] + pd.Timedelta(days=h)
        # most recent day with the target's weekday that is known at the origin
        back = 7 * int(np.ceil(h / 7))
        same = list(zip(f["site"], f["category"], f["target_date"] - pd.Timedelta(days=back)))
        f["last_same_dow_ratio"] = values.reindex(same).to_numpy() / f["level_28"].to_numpy()
        actual = list(zip(f["site"], f["category"], f["target_date"]))
        f["y"] = values.reindex(actual).to_numpy()
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out = out.join(_calendar(out["target_date"]))
    for k in KEYS:
        out[f"{k}_code"] = pd.Categorical(out[k], categories=categories[k]).codes
    out["y_ratio"] = out["y"] / out["level_28"]
    return out.dropna(subset=["last_same_dow_ratio"]).reset_index(drop=True)
