"""The forecasting models and the simple baselines they have to beat.

* ``QuantileForecaster``: gradient-boosted trees (scikit-learn's HistGradientBoostingRegressor)
  that predict the 10th, 50th and 90th percentile of a day's mean PM2.5. The median is the point
  forecast; the outer two give an 80 % range. Trees were chosen because they cope with missing
  values, need no scaling, and capture interactions such as "low wind *and* no rain".
* ``RidgeForecaster``: a linear model on the same features, to show whether the trees add anything.
* ``Climatology``: the typical value for this time of year.
* "Persistence" (tomorrow equals today) needs no class: it is the ``pm_lag1`` column.

PM2.5 is strongly right-skewed, so the models work on log(1 + PM2.5). Quantiles are unchanged by
such a monotone transformation, so the back-transformed quantiles are exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig


def quantile_names(quantiles: tuple[float, ...]) -> list[str]:
    return [f"p{round(q * 100)}" for q in quantiles]


class QuantileForecaster:
    def __init__(self, features: list[str], cfg: ModelConfig, seed: int = 0) -> None:
        self.features = list(features)
        self.cfg = cfg
        self.seed = seed
        self.names = quantile_names(cfg.quantiles)
        self.features_used: list[str] = []
        self._models: list[HistGradientBoostingRegressor] = []

    def fit(self, table: pd.DataFrame) -> QuantileForecaster:
        target = np.log1p(table["y"].to_numpy(dtype="float64"))
        # A column with no values at all (for example the Diwali feature in a training period
        # without a Diwali) cannot be binned by scikit-learn 1.9, and it carries no information.
        self.features_used = [c for c in self.features if table[c].notna().any()]
        features = table[self.features_used]
        self._models = []
        for q in self.cfg.quantiles:
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=self.cfg.max_iter,
                learning_rate=self.cfg.learning_rate,
                max_leaf_nodes=self.cfg.max_leaf_nodes,
                min_samples_leaf=self.cfg.min_samples_leaf,
                l2_regularization=self.cfg.l2_regularization,
                early_stopping=False,
                random_state=self.seed,
            )
            self._models.append(model.fit(features, target))
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """Quantile forecasts in µg/m³, one column per quantile, never crossing each other."""
        features = table[self.features_used]
        raw = np.column_stack([m.predict(features) for m in self._models])
        values = np.clip(np.expm1(np.sort(raw, axis=1)), 0.0, None)
        return pd.DataFrame(values, index=table.index, columns=self.names)


class RidgeForecaster:
    def __init__(self, features: list[str], alpha: float = 10.0) -> None:
        self.features = list(features)
        self._pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=alpha),
        )

    def fit(self, table: pd.DataFrame) -> RidgeForecaster:
        self._pipeline.fit(table[self.features], np.log1p(table["y"].to_numpy(dtype="float64")))
        return self

    def predict(self, table: pd.DataFrame) -> pd.Series:
        values = np.clip(np.expm1(self._pipeline.predict(table[self.features])), 0.0, None)
        return pd.Series(values, index=table.index)


class Climatology:
    """The median of past days from the same time of year (within ``half_window`` days)."""

    def __init__(self, half_window: int = 15, min_samples: int = 10) -> None:
        self.half_window = half_window
        self.min_samples = min_samples
        self._doy = np.array([])
        self._y = np.array([])

    def fit(self, target_dates: pd.DatetimeIndex, y: pd.Series | np.ndarray) -> Climatology:
        values = np.asarray(y, dtype="float64")
        keep = ~np.isnan(values)
        self._doy = pd.DatetimeIndex(target_dates).day_of_year.to_numpy()[keep]
        self._y = values[keep]
        return self

    def predict(self, target_dates: pd.DatetimeIndex) -> np.ndarray:
        doy = pd.DatetimeIndex(target_dates).day_of_year.to_numpy()
        out = np.full(len(doy), np.nan)
        if not len(self._y):
            return out
        gap = np.abs(doy[:, None] - self._doy[None, :])
        near = np.minimum(gap, 365 - gap) <= self.half_window
        for i in range(len(doy)):
            if near[i].sum() >= self.min_samples:
                out[i] = np.median(self._y[near[i]])
        return out
