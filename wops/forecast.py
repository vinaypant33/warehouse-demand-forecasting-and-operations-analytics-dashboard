"""Demand models and a weekly-origin backtest over the last weeks of history."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

from .demand import FEATURES, HORIZON, make_frame


class SameWeekdayNaive:
    """Last known value for the target's weekday: the planner's usual rule."""
    name = "same_weekday_naive"

    def fit(self, frame: pd.DataFrame) -> "SameWeekdayNaive":
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["last_same_dow_ratio"].to_numpy() * frame["level_28"].to_numpy()


class TrailingAverage:
    """Trailing 28-day mean, the number the current staffing plan is built on."""
    name = "trailing_28d"

    def fit(self, frame: pd.DataFrame) -> "TrailingAverage":
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["level_28"].to_numpy()


class RatioModel:
    """Any regressor trained on demand / 28-day level, scaled back to lines."""

    def __init__(self, name: str, estimator):
        self.name, self.estimator = name, estimator

    def fit(self, frame: pd.DataFrame) -> "RatioModel":
        self.estimator.fit(frame[FEATURES], frame["y_ratio"])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.clip(self.estimator.predict(frame[FEATURES]), 0, None) * frame["level_28"].to_numpy()


def make_model(name: str):
    if name == "same_weekday_naive":
        return SameWeekdayNaive()
    if name == "trailing_28d":
        return TrailingAverage()
    if name == "hist_gbm":
        return RatioModel(name, HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, categorical_features=[10, 11],
            random_state=0))
    if name == "xgboost":
        return RatioModel(name, XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            n_jobs=4, random_state=0))
    raise KeyError(f"unknown model {name!r}")


MODELS = ["same_weekday_naive", "trailing_28d", "hist_gbm", "xgboost"]


def wape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def backtest_origins(series: pd.DataFrame, weeks: int = 8, horizon: int = HORIZON) -> list[pd.Timestamp]:
    last_origin = series["date"].max() - pd.Timedelta(days=horizon)
    return [last_origin - pd.Timedelta(weeks=k) for k in range(weeks - 1, -1, -1)]


def backtest(series: pd.DataFrame, models=MODELS, weeks: int = 8, horizon: int = HORIZON) -> pd.DataFrame:
    """For each weekly origin, train on rows whose target day is on or before the origin."""
    frame = make_frame(series, horizon=horizon)
    preds = []
    for origin in backtest_origins(series, weeks, horizon):
        train = frame[(frame["target_date"] <= origin) & frame["y"].notna()]
        test = frame[frame["origin"] == origin]
        for name in models:
            model = make_model(name).fit(train)
            preds.append(test[["site", "category", "origin", "h", "target_date", "y"]].assign(
                model=name, forecast=model.predict(test)))
    return pd.concat(preds, ignore_index=True)


def leaderboard(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, p in preds.groupby("model"):
        site_day = p.groupby(["site", "target_date", "origin"])[["y", "forecast"]].sum()
        rows.append({"model": name, "wape": wape(p["y"], p["forecast"]),
                     "wape_site_day": wape(site_day["y"], site_day["forecast"]),
                     "wape_h1_7": wape(p.loc[p["h"] <= 7, "y"], p.loc[p["h"] <= 7, "forecast"]),
                     "wape_h8_14": wape(p.loc[p["h"] > 7, "y"], p.loc[p["h"] > 7, "forecast"]),
                     "bias": float((p["forecast"].sum() - p["y"].sum()) / p["y"].sum())})
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)


def make_quantile_model(q: float = 0.9) -> RatioModel:
    return RatioModel(f"p{int(q * 100)}", HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        categorical_features=[10, 11], random_state=0))


def quantile_coverage(series: pd.DataFrame, q: float = 0.9, weeks: int = 8, horizon: int = HORIZON) -> dict:
    """Share of backtest days whose actual demand stayed at or under the P-q forecast."""
    frame = make_frame(series, horizon=horizon)
    hits, total, uplift = 0, 0, []
    for origin in backtest_origins(series, weeks, horizon):
        train = frame[(frame["target_date"] <= origin) & frame["y"].notna()]
        test = frame[frame["origin"] == origin]
        upper = make_quantile_model(q).fit(train).predict(test)
        hits += int((test["y"].to_numpy() <= upper).sum())
        total += len(test)
        uplift.append(upper.sum() / test["level_28"].sum())
    return {"quantile": q, "coverage": hits / total, "rows": total,
            "mean_upper_vs_level": float(np.mean(uplift))}


def forecast_next(series: pd.DataFrame, model_name: str = "xgboost", horizon: int = HORIZON,
                  q: float | None = 0.9) -> pd.DataFrame:
    """Train on all history and forecast `horizon` days past the last day."""
    frame = make_frame(series, horizon=horizon)
    train = frame[frame["y"].notna()]
    origin = series["date"].max()
    future = frame[frame["origin"] == origin].copy()
    future["forecast"] = make_model(model_name).fit(train).predict(future)
    if q is not None:
        future[f"p{int(q * 100)}"] = np.maximum(make_quantile_model(q).fit(train).predict(future),
                                                future["forecast"])
    cols = ["site", "category", "target_date", "h", "forecast"] + ([f"p{int(q * 100)}"] if q else [])
    return future[cols].rename(columns={"target_date": "date"}).reset_index(drop=True)
