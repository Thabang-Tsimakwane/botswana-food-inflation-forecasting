import copy
import random
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn


def metrics(actual, predicted):
    a, p = np.asarray(actual).ravel(), np.asarray(predicted).ravel()
    return {"rmse": float(mean_squared_error(a, p) ** .5),
            "mae": float(mean_absolute_error(a, p)),
            "smape": float(100*np.mean(2*np.abs(p-a)/(np.abs(a)+np.abs(p)+1e-8)))}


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
    def __init__(self, n_features, hidden=24, horizon=12, dropout=.30):
        super().__init__(); self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout, self.head = nn.Dropout(dropout), nn.Linear(hidden, horizon)
    def forward(self, x):
        out, _ = self.lstm(x); return self.head(self.dropout(out[:, -1]))


class LSTMDirect:
    def __init__(self, n_features, horizon=12, seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
        self.x_scaler, self.y_scaler = StandardScaler(), StandardScaler()
        self.net = SmallLSTM(n_features, horizon=horizon)
    def _sx(self, x, fit=False):
        shape=x.shape; flat=x.reshape(-1, shape[-1])
        flat=self.x_scaler.fit_transform(flat) if fit else self.x_scaler.transform(flat)
        return flat.reshape(shape).astype(np.float32)
    def fit(self, xtr, ytr, xva, yva, epochs=300, patience=30):
        xt=torch.from_numpy(self._sx(xtr, True)); xv=torch.from_numpy(self._sx(xva))
        yt=torch.from_numpy(self.y_scaler.fit_transform(ytr).astype(np.float32))
        yv=torch.from_numpy(self.y_scaler.transform(yva).astype(np.float32))
        opt=torch.optim.AdamW(self.net.parameters(), lr=.004, weight_decay=.01); loss_fn=nn.MSELoss()
        best, state, stale, best_epoch=float("inf"), None, 0, 1
        for epoch in range(epochs):
            self.net.train(); opt.zero_grad(); loss=loss_fn(self.net(xt), yt); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step(); self.net.eval()
            with torch.no_grad(): val=float(loss_fn(self.net(xv), yv))
            if val < best-1e-6: best,state,stale,best_epoch=val,copy.deepcopy(self.net.state_dict()),0,epoch+1
            else:
                stale += 1
                if stale >= patience: break
        self.net.load_state_dict(state); self.epochs_trained=best_epoch; return self
    def fit_fixed(self, xtr, ytr, epochs):
        """Refit on all eligible data for an epoch count selected earlier."""
        xt=torch.from_numpy(self._sx(xtr, True))
        yt=torch.from_numpy(self.y_scaler.fit_transform(ytr).astype(np.float32))
        opt=torch.optim.AdamW(self.net.parameters(), lr=.004, weight_decay=.01)
        loss_fn=nn.MSELoss()
        for _ in range(epochs):
            self.net.train(); opt.zero_grad(); loss=loss_fn(self.net(xt),yt)
            loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(),1.0); opt.step()
        self.epochs_trained=epochs; return self
    def predict(self, x):
        self.net.eval()
        with torch.no_grad(): p=self.net(torch.from_numpy(self._sx(x))).numpy()
        return self.y_scaler.inverse_transform(p)
