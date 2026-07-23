
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

from src.data import load_monthly_features, make_direct_windows, TARGET
from src.models import metrics

ROOT = Path(__file__).parent
OUT = ROOT / "output"
frame = load_monthly_features(ROOT / "data" / "raw")
x, direct_y, origins = make_direct_windows(frame, lookback=24)
index = frame["FAO_23013"].to_numpy(float)

# Reconstruct aligned future index paths and known t-12 denominators.
future_index, prior_index, last_index = [], [], []
for origin in origins:
    end = frame.index.get_loc(origin) + 1
    future_index.append(index[end:end + 12])
    prior_index.append(index[end - 12:end])
    last_index.append(index[end - 1])
future_index, prior_index = np.asarray(future_index), np.asarray(prior_index)
last_index = np.asarray(last_index)
log_growth_y = np.log(future_index / last_index[:, None])

inner_train = origins <= pd.Timestamp("2017-12-01")
inner_val = (origins >= pd.Timestamp("2018-01-01")) & (origins <= pd.Timestamp("2020-12-01"))
train = origins <= pd.Timestamp("2020-12-01")
test = (origins >= pd.Timestamp("2021-12-01")) & (origins <= pd.Timestamp("2022-12-01"))


class CompactLSTM(nn.Module):
    def __init__(self, features, hidden=24):
        super().__init__()
        self.lstm = nn.LSTM(features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.30), nn.Linear(hidden, 12))
    def forward(self, z):
        out, _ = self.lstm(z)
        return self.head(out[:, -1])


def scale(train_mask, other_mask, target):
    sx, sy = StandardScaler(), StandardScaler()
    sx.fit(x[train_mask].reshape(-1, x.shape[-1])); sy.fit(target[train_mask])
    def tx(values):
        return sx.transform(values.reshape(-1, x.shape[-1])).reshape(values.shape).astype("float32")
    return (tx(x[train_mask]), sy.transform(target[train_mask]).astype("float32"),
            tx(x[other_mask]), sy.transform(target[other_mask]).astype("float32"), sy)


def choose_epochs(target, seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    a, b, c, d, _ = scale(inner_train, inner_val, target)
    net = CompactLSTM(x.shape[-1]); opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.01)
    loss_fn = nn.MSELoss(); xa, ya, xv, yv = map(torch.from_numpy, (a, b, c, d))
    best, chosen, stale = float("inf"), 1, 0
    for epoch in range(1, 351):
        net.train(); opt.zero_grad(); loss_fn(net(xa), ya).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); net.eval()
        with torch.no_grad(): score = float(loss_fn(net(xv), yv))
        if score < best - 1e-6: best, chosen, stale = score, epoch, 0
        else:
            stale += 1
            if stale >= 35: break
    return chosen


def fit_predict(target, epochs, seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    a, b, c, _, sy = scale(train, test, target)
    net = CompactLSTM(x.shape[-1]); opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.01)
    loss_fn = nn.MSELoss(); xa, ya = torch.from_numpy(a), torch.from_numpy(b)
    for _ in range(epochs):
        net.train(); opt.zero_grad(); loss_fn(net(xa), ya).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval()
    with torch.no_grad(): pred = net(torch.from_numpy(c)).numpy()
    return sy.inverse_transform(pred), net, sy


predictions, epochs_used = {}, {}
for name, target in (("direct_inflation", direct_y),
                     ("raw_index", future_index),
                     ("log_index_growth", log_growth_y)):
    epochs = choose_epochs(target); epochs_used[name] = epochs
    raw, _, _ = fit_predict(target, epochs)
    if name == "direct_inflation":
        predictions[name] = raw
    elif name == "raw_index":
        predictions[name] = 100 * (raw / prior_index[test] - 1)
    else:
        predicted_index = last_index[test, None] * np.exp(raw)
        predictions[name] = 100 * (predicted_index / prior_index[test] - 1)

rows = []
for name, pred in predictions.items():
    rows.append({"model": name, "scope": "all 13 untouched origins", **metrics(direct_y[test], pred)})
    for i, origin in enumerate(origins[test]):
        rows.append({"model": name, "scope": str(origin.date()), **metrics(direct_y[test][i], pred[i])})
results = pd.DataFrame(rows)
summary = results[results.scope == "all 13 untouched origins"].sort_values("rmse")
results.to_csv(OUT / "index_target_lstm_backtests.csv", index=False)
payload = {"protocol": "Inner 2018-2020 epoch selection; untouched 2022-2023 target evaluation.",
           "epochs": epochs_used, "winner": summary.iloc[0].model,
           "summary": summary.to_dict("records"),
           "official_predictions_changed": False}
(OUT / "index_target_lstm_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(summary.round(3).to_string(index=False)); print("Epochs:", epochs_used)
