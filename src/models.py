import copy
import random
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn


def metrics(actual, predicted):
    a, p = np.asarray(actual).ravel(), np.asarray(predicted).ravel()
    return {"rmse": float(mean_squared_error(a, p) ** .5),
            "mae": float(mean_absolute_error(a, p)),
            "smape": float(100*np.mean(2*np.abs(p-a)/(np.abs(a)+np.abs(p)+1e-8)))}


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


class SARIMAXExogenous:
    """SARIMAX model with exogenous variables for scenario analysis."""

    def __init__(self, order, seasonal_order, exog_columns):
        self.order = order
        self.seasonal_order = seasonal_order
        self.exog_columns = exog_columns
        self.result = None
        self.target_series = None

    def fit(self, target: pd.Series, exog: pd.DataFrame):
        """Fit SARIMAX model with exogenous variables."""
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

    def forecast_last_known(self, horizon: int = 12) -> np.ndarray:
        """Forecast using the last known exogenous values."""
        if self.result is None:
            raise ValueError("Model must be fitted first")
        last_exog = self.result.model.exog[-1:].repeat(horizon, axis=0)
        fc = self.result.get_forecast(horizon, exog=last_exog)
        return fc.predicted_mean.values

    def forecast_with_exog(self, future_exog: pd.DataFrame, horizon: int = 12) -> np.ndarray:
        """Forecast with specified future exogenous values."""
        if self.result is None:
            raise ValueError("Model must be fitted first")
        fc = self.result.get_forecast(horizon, exog=future_exog)
        return fc.predicted_mean.values
