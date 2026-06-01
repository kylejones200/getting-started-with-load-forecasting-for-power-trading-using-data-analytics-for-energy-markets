"""Energy load forecasting: LSTM, Transformer, and TCN comparison.

Extracted from ``07_Energy-Load-Forecasting-Deep-Learning.md``; blocks follow the article order.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

ts_scaled = None
seq_length = 24
forecast_horizon = 12
X_train = X_test = y_train = y_test = None
X_train_lstm = X_test_lstm = None
results: dict = {}
lstm_model = transformer_model = tcn_model = None


class _LstmForecaster(nn.Module):
    def __init__(self, seq_length: int, forecast_horizon: int):
        super().__init__()
        self.lstm = nn.LSTM(1, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, forecast_horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class _TcnForecaster(nn.Module):
    def __init__(self, seq_length: int, forecast_horizon: int, channels: int = 64):
        super().__init__()
        layers = []
        in_ch = 1
        for i in range(3):
            dilation = 2**i
            padding = dilation
            layers.extend(
                [
                    nn.Conv1d(in_ch, channels, 3, padding=padding, dilation=dilation),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                ]
            )
            in_ch = channels
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(channels, 64), nn.ReLU(), nn.Linear(64, forecast_horizon)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv(x)[:, :, -1]
        return self.head(x)


class _TransformerForecaster(nn.Module):
    """Transformer forecaster (auto-generated PyTorch replacement for Keras)."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        ff_dim: int = 128,
        num_layers: int = 2,
        output_size: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, ff_dim, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.encoder(x)
        return self.fc(x[:, -1, :])


def _predict_torch(model: nn.Module, X_test) -> np.ndarray:
    """Replace model.predict()."""
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X_test)).numpy()


def _train_torch(
    model: nn.Module,
    X_train,
    y_train,
    *,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 0.001,
    validation_split: float = 0.2,
    patience: int = 15,
) -> nn.Module:
    """Standard training loop replacing  + model.fit()."""
    X_t = torch.FloatTensor(X_train)
    y_t = torch.FloatTensor(y_train)
    if y_t.dim() == 1:
        y_t = y_t.unsqueeze(1)
    n_val = max(1, int(len(X_t) * validation_split))
    X_val, y_val = (X_t[-n_val:], y_t[-n_val:])
    X_tr, y_tr = (X_t[:-n_val], y_t[:-n_val])
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best, wait = (float("inf"), 0)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        if val_loss < best:
            best, wait = (val_loss, 0)
        else:
            wait += 1
            if wait >= patience:
                break
    return model


def create_sequences(data, seq_length, forecast_horizon=12):
    X, y = ([], [])
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length : i + seq_length + forecast_horizon])
    return (np.array(X), np.array(y))


def load_and_prepare_data() -> None:
    global ts_scaled, X_train, X_test, y_train, y_test, X_train_lstm, X_test_lstm
    data_path = BASE_DIR / "data" / "use_OK.csv"
    if data_path.exists():
        df = pd.read_csv(data_path)
        use_cols = [col for col in df.columns if col.isdigit()]
        year_totals = df[use_cols].apply(pd.to_numeric, errors="coerce").sum(axis=0)
        ts = pd.Series(
            data=year_totals.values, index=pd.to_datetime(year_totals.index, format="%Y")
        ).sort_index()
    else:
        years = pd.date_range("1990", periods=120, freq="YS")
        values = 50000 + np.cumsum(np.random.normal(500, 100, len(years)))
        ts = pd.Series(values, index=years)
    ts = ts.interpolate(method="linear")
    logger.info("Time series length: %s", len(ts))
    logger.info("Date range: %s to %s", ts.index.min(), ts.index.max())
    scaler = MinMaxScaler()
    ts_scaled = scaler.fit_transform(ts.values.reshape(-1, 1)).flatten()
    X, y = create_sequences(ts_scaled, seq_length, forecast_horizon)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    logger.info("Training samples: %s", len(X_train))
    logger.info("Test samples: %s", len(X_test))
    torch.manual_seed(42)
    X_train_lstm = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test_lstm = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)


def train_lstm() -> None:
    global lstm_model, results
    results = {}
    lstm_model = _LstmForecaster(seq_length, forecast_horizon)
    start = time.time()
    _train_torch(lstm_model, X_train_lstm, y_train, epochs=15)
    lstm_time = time.time() - start
    lstm_pred = _predict_torch(lstm_model, X_test_lstm)
    lstm_mae = mean_absolute_error(y_test[:, 0], lstm_pred[:, 0])
    lstm_rmse = np.sqrt(mean_squared_error(y_test[:, 0], lstm_pred[:, 0]))
    logger.info("LSTM MAE: %.4f", lstm_mae)
    logger.info("LSTM RMSE: %.4f", lstm_rmse)
    logger.info("LSTM training time: %.2f seconds", lstm_time)
    results["LSTM"] = {"MAE": lstm_mae, "RMSE": lstm_rmse, "Time": lstm_time}


def train_transformer() -> None:
    global transformer_model, results
    transformer_model = _TransformerForecaster(n_features=1, output_size=forecast_horizon)
    start = time.time()
    _train_torch(transformer_model, X_train_lstm, y_train, epochs=15)
    transformer_time = time.time() - start
    transformer_pred = _predict_torch(transformer_model, X_test_lstm)
    transformer_mae = mean_absolute_error(y_test[:, 0], transformer_pred[:, 0])
    transformer_rmse = np.sqrt(mean_squared_error(y_test[:, 0], transformer_pred[:, 0]))
    logger.info("Transformer MAE: %.4f", transformer_mae)
    logger.info("Transformer RMSE: %.4f", transformer_rmse)
    logger.info("Transformer training time: %.2f seconds", transformer_time)
    results["Transformer"] = {
        "MAE": transformer_mae,
        "RMSE": transformer_rmse,
        "Time": transformer_time,
    }


def train_tcn() -> None:
    global tcn_model, results
    tcn_model = _TcnForecaster(seq_length, forecast_horizon)
    start = time.time()
    _train_torch(tcn_model, X_train_lstm, y_train, epochs=15)
    tcn_time = time.time() - start
    tcn_pred = _predict_torch(tcn_model, X_test_lstm)
    tcn_mae = mean_absolute_error(y_test[:, 0], tcn_pred[:, 0])
    tcn_rmse = np.sqrt(mean_squared_error(y_test[:, 0], tcn_pred[:, 0]))
    logger.info("TCN MAE: %.4f", tcn_mae)
    logger.info("TCN RMSE: %.4f", tcn_rmse)
    logger.info("TCN training time: %.2f seconds", tcn_time)
    results["TCN"] = {"MAE": tcn_mae, "RMSE": tcn_rmse, "Time": tcn_time}


def plot_compare_and_save() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    mae_vals = [results[m]["MAE"] for m in results]
    axes[0].bar(results.keys(), mae_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8)
    axes[0].set_title("Mean Absolute Error", fontweight="bold")
    axes[0].set_ylabel("MAE")
    rmse_vals = [results[m]["RMSE"] for m in results]
    axes[1].bar(results.keys(), rmse_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8)
    axes[1].set_title("Root Mean Squared Error", fontweight="bold")
    axes[1].set_ylabel("RMSE")
    time_vals = [results[m]["Time"] for m in results]
    axes[2].bar(results.keys(), time_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8)
    axes[2].set_title("Training Time", fontweight="bold")
    axes[2].set_ylabel("Seconds")
    plt.tight_layout()
    plt.savefig("dl_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("=== DEEP LEARNING ARCHITECTURE COMPARISON ===")
    logger.info(f"{'Model':<15} {'MAE':<12} {'RMSE':<12} {'Time (s)':<12}")
    for model, metrics in results.items():
        logger.info(
            f"{model:<15} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f} {metrics['Time']:<12.2f}"
        )

    torch.save(lstm_model.state_dict(), "lstm_energy_forecast.pt")
    torch.save(transformer_model.state_dict(), "transformer_energy_forecast.pt")
    torch.save(tcn_model.state_dict(), "tcn_energy_forecast.pt")


def main() -> None:
    load_and_prepare_data()
    train_lstm()
    train_transformer()
    train_tcn()
    plot_compare_and_save()


if __name__ == "__main__":
    main()
