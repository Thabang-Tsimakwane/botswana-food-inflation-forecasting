import copy
import random
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn


def metrics(actual, predicted):
    """Compute forecast evaluation metrics.
    
    Args:
        actual: Ground truth values (array-like).
        predicted: Forecasted values (array-like).
        
    Returns:
        Dict with RMSE, MAE, and SMAPE (symmetric MAPE with epsilon).
    """
    a, p = np.asarray(actual).ravel(), np.asarray(predicted).ravel()
    return {"rmse": float(mean_squared_error(a, p) ** .5),
            "mae": float(mean_absolute_error(a, p)),
            "smape": float(100 * np.mean(2 * np.abs(p - a) / (np.abs(a) + np.abs(p) + 1e-8)))}


class SARIMAXExogenous:
    """Seasonal ARIMA model with a fixed, explicitly named exogenous contract.

    The estimator is fitted on contemporaneous observations. At forecast time,
    :meth:`forecast_last_known` repeats the final exogenous row available at the
    forecast origin. Consequently, evaluation never reads exogenous values from
    the holdout horizon.

    Parameters
    ----------
    order:
        Non-seasonal ``(p, d, q)`` order.
    seasonal_order:
        Seasonal ``(P, D, Q, s)`` order.
    exog_columns:
        Ordered feature names used during fitting and forecasting.
    """

    def __init__(
        self,
        order: tuple[int, int, int],
        seasonal_order: tuple[int, int, int, int],
        exog_columns: Sequence[str],
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.exog_columns = tuple(exog_columns)
        self.result = None

    def fit(
        self, target: pd.Series, exog: pd.DataFrame
    ) -> "SARIMAXExogenous":
        """Fit to aligned target and exogenous observations."""
        missing = set(self.exog_columns).difference(exog.columns)
        if missing:
            raise ValueError(f"Missing exogenous columns: {sorted(missing)}")
        joined = pd.concat(
            [target.rename("_target"), exog.loc[:, self.exog_columns]], axis=1
        ).dropna()
        if joined.empty:
            raise ValueError("No complete observations are available for fitting")
        self.last_exog_ = joined.loc[:, self.exog_columns].iloc[-1].copy()
        self.exog_mean_ = joined.loc[:, self.exog_columns].mean()
        self.exog_scale_ = joined.loc[:, self.exog_columns].std().replace(0, 1.0)
        scaled_exog = (
            joined.loc[:, self.exog_columns] - self.exog_mean_
        ) / self.exog_scale_
        self.result = SARIMAX(
            joined["_target"],
            exog=scaled_exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=200)
        return self

    def forecast(
        self, horizon: int, future_exog: pd.DataFrame
    ) -> np.ndarray:
        """Forecast with a caller-supplied, column-validated exogenous path."""
        if self.result is None:
            raise RuntimeError("The model must be fitted before forecasting")
        if horizon < 1 or len(future_exog) != horizon:
            raise ValueError("future_exog length must equal the positive horizon")
        path = future_exog.loc[:, self.exog_columns].astype(float)
        path = (path - self.exog_mean_) / self.exog_scale_
        return np.asarray(self.result.forecast(horizon, exog=path), dtype=float)

    def forecast_last_known(self, horizon: int) -> np.ndarray:
        """Forecast while holding every driver at its last observed value."""
        if self.result is None:
            raise RuntimeError("The model must be fitted before forecasting")
        path = pd.DataFrame(
            np.repeat(self.last_exog_.to_numpy()[None, :], horizon, axis=0),
            columns=self.exog_columns,
        )
        return self.forecast(horizon, path)


class SmallLSTM(nn.Module):
    """Lightweight LSTM for direct multi-horizon forecasting.
    
    Architecture: 1 LSTM layer -> Dropout -> Linear head (12 outputs).
    Uses last hidden state for prediction (many-to-one).
    """
    def __init__(self, n_features, hidden=24, horizon=12, dropout=.30):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout, self.head = nn.Dropout(dropout), nn.Linear(hidden, horizon)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1]))


class LSTMDirect:
    """Direct multi-horizon LSTM trainer with chronological validation.
    
    - Standardizes features and targets per-fold (no leakage).
    - Uses AdamW with weight decay, gradient clipping, early stopping.
    - Inner CV selects epoch count; refits on full training set.
    - Fixed random seed (42) for reproducibility.
    """
    def __init__(self, n_features, horizon=12, seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
        self.x_scaler, self.y_scaler = StandardScaler(), StandardScaler()
        self.net = SmallLSTM(n_features, horizon=horizon)
        
    def _sx(self, x, fit=False):
        """Scale features using fitted scaler."""
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        flat = self.x_scaler.fit_transform(flat) if fit else self.x_scaler.transform(flat)
        return flat.reshape(shape).astype(np.float32)
        
    def fit(self, xtr, ytr, xva, yva, epochs=300, patience=30):
        """Train with early stopping on validation set.
        
        Args:
            xtr, ytr: Training windows and targets.
            xva, yva: Validation windows and targets.
            epochs: Max training epochs.
            patience: Early stopping patience.
            
        Returns:
            Self (for chaining). Best epoch stored in self.epochs_trained.
        """
        xt = torch.from_numpy(self._sx(xtr, True))
        xv = torch.from_numpy(self._sx(xva))
        yt = torch.from_numpy(self.y_scaler.fit_transform(ytr).astype(np.float32))
        yv = torch.from_numpy(self.y_scaler.transform(yva).astype(np.float32))
        
        opt = torch.optim.AdamW(self.net.parameters(), lr=.004, weight_decay=.01)
        loss_fn = nn.MSELoss()
        best, state, stale, best_epoch = float("inf"), None, 0, 1
        
        for epoch in range(epochs):
            self.net.train()
            opt.zero_grad()
            loss = loss_fn(self.net(xt), yt)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            self.net.eval()
            with torch.no_grad():
                val = float(loss_fn(self.net(xv), yv))
            if val < best - 1e-6:
                best, state, stale, best_epoch = val, copy.deepcopy(self.net.state_dict()), 0, epoch + 1
            else:
                stale += 1
                if stale >= patience:
                    break
        self.net.load_state_dict(state)
        self.epochs_trained = best_epoch
        return self
        
    def fit_fixed(self, xtr, ytr, epochs):
        """Refit on all eligible data for a pre-selected epoch count.
        
        Used after inner CV selects optimal epoch count.
        """
        xt = torch.from_numpy(self._sx(xtr, True))
        yt = torch.from_numpy(self.y_scaler.fit_transform(ytr).astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=.004, weight_decay=.01)
        loss_fn = nn.MSELoss()
        for _ in range(epochs):
            self.net.train()
            opt.zero_grad()
            loss = loss_fn(self.net(xt), yt)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
        self.epochs_trained = epochs
        return self
        
    def predict(self, x):
        """Predict on new windows (inverse-transforms to original scale)."""
        self.net.eval()
        with torch.no_grad(): p=self.net(torch.from_numpy(self._sx(x))).numpy()
        return self.y_scaler.inverse_transform(p)
        with torch.no_grad():
            p = self.net(torch.from_numpy(self._sx(x))).numpy()
        return self.y_scaler.inverse_transform(p)


class SARIMAXExogenous:
    """SARIMAX wrapper for scenario analysis with exogenous variables.
    
    Uses same SARIMA order as Index SARIMA: (1,1,1) x (0,1,1,12).
    Provides forecast methods for baseline and shocked exogenous paths.
    """
    def __init__(self, order, seasonal_order, exog_columns):
        self.order = order
        self.seasonal_order = seasonal_order
        self.exog_columns = exog_columns
        self.result = None
        self.target_series = None

    def fit(self, target, exog):
        """Fit SARIMAX model with exogenous variables.
        
        Args:
            target: Endogenous series (FAO_23013 index).
            exog: Exogenous DataFrame aligned with target.
        """
        import warnings
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                target,
                exog=exog,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.result = model.fit(disp=False, maxiter=200)
        self.target_series = target
        return self

    def forecast_last_known(self, horizon=12):
        """Forecast using last observed exogenous values (baseline)."""
        if self.result is None:
            raise ValueError("Model must be fitted first")
        last_exog = self.result.model.exog[-1:].repeat(horizon, axis=0)
        fc = self.result.get_forecast(horizon, exog=last_exog)
        return fc.predicted_mean.values

    def forecast_with_exog(self, future_exog, horizon=12):
        """Forecast with user-specified future exogenous values."""
        if self.result is None:
            raise ValueError("Model must be fitted first")
        fc = self.result.get_forecast(horizon, exog=future_exog)
        return fc.predicted_mean.values
