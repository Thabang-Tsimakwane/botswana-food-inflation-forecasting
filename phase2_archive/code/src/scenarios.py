"""Transparent scenario transmission for the two declared forecast models.

Neither the Phase 1 SARIMA nor the direct LSTM consumes unknown future macro
paths. Phase 2 scenarios are therefore implemented as a common empirical
overlay: each model produces its genuine baseline, and a historically fitted
response bridge maps quantified shocks into horizon-specific index-growth
adjustments. This is a stress test, not a causal structural model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


FOOD_COLUMNS = [
    "WB_Maize",
    "WB_Sorghum",
    "WB_Wheat_US_SRW",
    "WB_Palm_oil",
    "WB_Soybeans",
    "WB_Sugar_world",
]


@dataclass(frozen=True)
class Scenario:
    """A level shock relative to the December 2023 baseline."""

    name: str
    brent_pct: float
    bdi_pct: float
    food_pct: float
    description: str

    def to_dict(self) -> dict:
        return asdict(self)


MANDATORY_HORMUZ = Scenario(
    name="Strait of Hormuz disruption",
    brent_pct=55.0,
    bdi_pct=-30.0,
    food_pct=18.0,
    description=(
        "Official mandatory stress: Brent +55%, Baltic Dry Index -30%, "
        "and the global food-price basket +18%."
    ),
)


REGIONAL_DROUGHT = Scenario(
    name="Regional drought and staple shock",
    brent_pct=10.0,
    bdi_pct=5.0,
    food_pct=25.0,
    description=(
        "Self-designed Southern African drought stress: global staple prices "
        "+25%, Brent +10%, and freight costs +5%."
    ),
)


def _safe_pct_change(values: pd.Series, periods: int = 12) -> pd.Series:
    return 100 * values.replace(0, np.nan).pct_change(periods, fill_method=None)


def make_bridge_dataset(
    frame: pd.DataFrame,
    horizon: int = 12,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Build origin-level predictors and future cumulative index responses."""
    food_basket = frame[FOOD_COLUMNS].apply(np.log).mean(axis=1)
    predictor_frame = pd.DataFrame(
        {
            "index_yoy": _safe_pct_change(frame["FAO_23013"]),
            "brent_yoy": _safe_pct_change(frame["Brent_USD_per_barrel"]),
            "bdi_yoy": _safe_pct_change(frame["BDI_mean"]),
            "food_yoy": 100 * food_basket.diff(12),
        },
        index=frame.index,
    )
    index = frame["FAO_23013"].to_numpy(dtype=float)
    rows_x, rows_y, origins = [], [], []
    for position in range(12, len(frame) - horizon):
        x_row = predictor_frame.iloc[position]
        if x_row.isna().any():
            continue
        future_growth = 100 * np.log(
            index[position + 1 : position + horizon + 1] / index[position]
        )
        if len(future_growth) != horizon or not np.isfinite(future_growth).all():
            continue
        rows_x.append(x_row.to_numpy(dtype=float))
        rows_y.append(future_growth)
        origins.append(frame.index[position])
    return (
        np.asarray(rows_x),
        np.asarray(rows_y),
        pd.DatetimeIndex(origins),
    )


class ScenarioBridge:
    """Horizon-specific, sign-constrained ridge stress-transmission model."""

    feature_names = ("index_yoy", "brent_yoy", "bdi_yoy", "food_yoy")

    def __init__(self, alpha: float | None = None):
        self.alpha = alpha

    @staticmethod
    def _choose_alpha(x: np.ndarray, y: np.ndarray) -> float:
        candidates = np.logspace(-2, 3, 12)
        splitter = TimeSeriesSplit(n_splits=5)
        scores = []
        for alpha in candidates:
            fold_scores = []
            for train_idx, test_idx in splitter.split(x):
                scaler = StandardScaler().fit(x[train_idx])
                model = Ridge(alpha=alpha, positive=True).fit(
                    scaler.transform(x[train_idx]), y[train_idx]
                )
                prediction = model.predict(scaler.transform(x[test_idx]))
                fold_scores.append(mean_squared_error(y[test_idx], prediction))
            scores.append(float(np.mean(fold_scores)))
        return float(candidates[int(np.argmin(scores))])

    def fit(
        self,
        frame: pd.DataFrame,
        bootstrap_samples: int = 400,
        seed: int = 42,
    ) -> "ScenarioBridge":
        x, y, origins = make_bridge_dataset(frame)
        self.x, self.y, self.origins = x, y, origins
        self.scaler = StandardScaler().fit(x)
        transformed = self.scaler.transform(x)
        self.alpha_ = self.alpha or self._choose_alpha(x, y)
        self.model = Ridge(alpha=self.alpha_, positive=True).fit(transformed, y)
        self.baseline_x_ = x[-1].copy()

        rng = np.random.default_rng(seed)
        n_rows = len(x)
        block_length = 12
        boot_models = []
        for _ in range(bootstrap_samples):
            starts = rng.integers(0, n_rows - block_length + 1,
                                  size=int(np.ceil(n_rows / block_length)))
            sample_idx = np.concatenate(
                [np.arange(start, start + block_length) for start in starts]
            )[:n_rows]
            scaler = StandardScaler().fit(x[sample_idx])
            model = Ridge(alpha=self.alpha_, positive=True).fit(
                scaler.transform(x[sample_idx]), y[sample_idx]
            )
            boot_models.append((scaler, model))
        self.bootstrap_models_ = boot_models
        return self

    @staticmethod
    def _shocked_x(base: np.ndarray, scenario: Scenario) -> np.ndarray:
        shocked = np.asarray(base, dtype=float).copy()
        shocked[1] += scenario.brent_pct
        shocked[2] += scenario.bdi_pct
        shocked[3] += scenario.food_pct
        return shocked

    def effect(self, scenario: Scenario) -> pd.DataFrame:
        """Return point and 95% interval for the inflation-point overlay."""
        base = self.baseline_x_[None, :]
        shocked = self._shocked_x(self.baseline_x_, scenario)[None, :]
        point = (
            self.model.predict(self.scaler.transform(shocked))
            - self.model.predict(self.scaler.transform(base))
        )[0]
        draws = []
        for scaler, model in self.bootstrap_models_:
            draws.append(
                (
                    model.predict(scaler.transform(shocked))
                    - model.predict(scaler.transform(base))
                )[0]
            )
        draws = np.asarray(draws)
        lower = np.quantile(draws, 0.025, axis=0)
        upper = np.quantile(draws, 0.975, axis=0)
        return pd.DataFrame(
            {
                "effect": point,
                "effect_lower": np.minimum(lower, point),
                "effect_upper": np.maximum(upper, point),
            }
        )

    def sensitivity(
        self,
        variable: str,
        values: list[float] | np.ndarray,
        reference: Scenario,
    ) -> pd.DataFrame:
        """Vary one shock while holding the other official assumptions fixed."""
        if variable not in {"brent_pct", "bdi_pct", "food_pct"}:
            raise ValueError(f"Unsupported sensitivity variable: {variable}")
        rows = []
        for value in values:
            scenario_values = reference.to_dict()
            scenario_values[variable] = float(value)
            scenario_values["name"] = f"{reference.name}: {variable}={value:g}"
            scenario = Scenario(**scenario_values)
            effect = self.effect(scenario)
            rows.append(
                {
                    "variable": variable,
                    "shock_pct": float(value),
                    "mean_12m_effect": float(effect["effect"].mean()),
                    "peak_effect": float(effect["effect"].max()),
                    "month_of_peak": int(effect["effect"].to_numpy().argmax() + 1),
                }
            )
        return pd.DataFrame(rows)

    def metadata(self) -> dict:
        coefficients = {}
        for horizon, row in enumerate(np.asarray(self.model.coef_), 1):
            coefficients[str(horizon)] = {
                name: float(value / scale)
                for name, value, scale in zip(
                    self.feature_names, row, self.scaler.scale_
                )
            }
        return {
            "method": "positive ridge response bridge with moving-block bootstrap",
            "alpha": float(self.alpha_),
            "training_rows": int(len(self.x)),
            "first_origin": str(self.origins.min().date()),
            "last_origin": str(self.origins.max().date()),
            "bootstrap_samples": int(len(self.bootstrap_models_)),
            "coefficients_by_horizon": coefficients,
            "caveat": (
                "Stress-test association, not a structural causal estimate. "
                "The same overlay is applied to each model's genuine baseline."
            ),
        }


def apply_scenario(
    baseline: pd.DataFrame,
    effect: pd.DataFrame,
) -> pd.DataFrame:
    """Combine a baseline forecast interval with bridge uncertainty."""
    if len(baseline) != len(effect):
        raise ValueError("Baseline and scenario effect horizons must match")
    result = baseline.reset_index(drop=True).copy()
    adjustment = effect.reset_index(drop=True)
    result["forecast"] = result["forecast"] + adjustment["effect"]
    result["lower"] = result["lower"] + adjustment["effect_lower"]
    result["upper"] = result["upper"] + adjustment["effect_upper"]
    result["scenario_effect"] = adjustment["effect"]
    result["lower"], result["upper"] = (
        np.minimum(result["lower"], result["upper"]),
        np.maximum(result["lower"], result["upper"]),
    )
    return result
