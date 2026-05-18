#!/usr/bin/env python3
"""
Generated script to create Tufte-style visualizations
"""

import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signalplot
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential
from torch.utils.data import DataLoader, TensorDataset


class _TransformerForecaster(nn.Module):
    """Transformer forecaster (auto-generated PyTorch replacement for Keras)."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        ff_dim: int = 128,
        num_layers: int = 2,
        output_size: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, ff_dim, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.encoder(x)
        return self.fc(x[:, -1, :])


def _train_torch(
    model: nn.Module,
    X_train,
    y_train,
    *,
    epochs: int = 50,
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
    X_val, y_val = X_t[-n_val:], y_t[-n_val:]
    X_tr, y_tr = X_t[:-n_val], y_t[:-n_val]
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best, wait = float("inf"), 0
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
            best, wait = val_loss, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return model


def _predict_torch(model: nn.Module, X_test) -> "np.ndarray":
    """Replace model.predict()."""
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X_test)).numpy()


class _TransformerForecaster(nn.Module):
    """Transformer forecaster (auto-generated PyTorch replacement for Keras)."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        ff_dim: int = 128,
        num_layers: int = 2,
        output_size: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, ff_dim, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.encoder(x)
        return self.fc(x[:, -1, :])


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
    X_val, y_val = X_t[-n_val:], y_t[-n_val:]
    X_tr, y_tr = X_t[:-n_val], y_t[:-n_val]
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best, wait = float("inf"), 0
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
            best, wait = val_loss, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return model


def _predict_torch(model: nn.Module, X_test) -> "np.ndarray":
    """Replace model.predict()."""
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X_test)).numpy()


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as _f:
        import yaml as _yaml

        return _yaml.safe_load(_f) or {}


logger = logging.getLogger(__name__)



# Set random seeds
np.random.seed(42)

# Tufte-style configuration
signalplot.apply(font_family="serif")

images_dir = Path("images")
images_dir.mkdir(exist_ok=True)

# Update all savefig calls to use images_dir
original_savefig = plt.savefig


def savefig_tufte(filename, **kwargs):
    """Wrapper to save figures in images directory with Tufte style"""
    if not str(filename).startswith("/") and not str(filename).startswith("images/"):
        filename = images_dir / filename
    original_savefig(filename, **kwargs)
    logger.info(f"Saved: {filename}")


plt.savefig = savefig_tufte

# Code blocks from article

# Code block 1

# Load energy consumption data
data_path = Path("../../geospatial/datasets/use_OK.csv")
df = pd.read_csv(data_path)

use_cols = [col for col in df.columns if col.isdigit()]
df_long = df.melt(
    id_vars=["State", "MSN"], value_vars=use_cols, var_name="Year", value_name="Value"
)

df_long["Year"] = pd.to_datetime(df_long["Year"], format="%Y")
df_long = df_long.sort_values("Year")

total_use = df_long[df_long["MSN"].str.contains("TOT", na=False)].copy()
total_use = total_use.groupby("Year")["Value"].sum().reset_index()
total_use = total_use[total_use["Value"].notna() & (total_use["Value"] > 0)]

ts = total_use.set_index("Year")["Value"]
ts = ts.interpolate(method="linear").sort_index()

logger.info(f"Time series length: {len(ts)}")
logger.info(f"Date range: {ts.index.min()} to {ts.index.max()}")

# Code block 2

scaler = MinMaxScaler()
ts_scaled = scaler.fit_transform(ts.values.reshape(-1, 1)).flatten()


def create_sequences(data, seq_length, forecast_horizon=12):
    X, y = [], []
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length : i + seq_length + forecast_horizon])
    return np.array(X), np.array(y)


seq_length = 24
forecast_horizon = 12

X, y = create_sequences(ts_scaled, seq_length, forecast_horizon)

split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

logger.info(f"Training samples: {len(X_train)}")
logger.info(f"Test samples: {len(X_test)}")

# Code block 3

if tf is not None:
    torch.manual_seed(42)

# Reshape for LSTM
X_train_lstm = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_lstm = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build LSTM model
lstm_model = Sequential(
    [
        LSTM(64, return_sequences=True, input_shape=(seq_length, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(forecast_horizon),
    ]
)

# Train
start_time = time.time()
early_stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
history_lstm = _train_torch(lstm_model, X_train_lstm, y_train)
lstm_time = time.time() - start_time

lstm_pred = _predict_torch(lstm_model, X_test_lstm, verbose=0)

# Evaluate

lstm_mae = mean_absolute_error(y_test[:, 0], lstm_pred[:, 0])
lstm_rmse = np.sqrt(mean_squared_error(y_test[:, 0], lstm_pred[:, 0]))

logger.info(f"LSTM MAE: {lstm_mae:.4f}")
logger.info(f"LSTM RMSE: {lstm_rmse:.4f}")
logger.info(f"LSTM training time: {lstm_time:.2f} seconds")


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    attention = MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(inputs, inputs)
    attention = Dropout(dropout)(attention)
    attention = LayerNormalization(epsilon=1e-6)(inputs + attention)
    ffn = Dense(ff_dim, activation="relu")(attention)
    ffn = Dense(inputs.shape[-1])(ffn)
    ffn = Dropout(dropout)(ffn)
    outputs = LayerNormalization(epsilon=1e-6)(attention + ffn)
    return outputs


def build_transformer(
    seq_length, forecast_horizon, head_size=64, num_heads=4, ff_dim=128, num_layers=2
):
    inputs = Input(shape=(seq_length, 1))
    x = inputs
    for _ in range(num_layers):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout=0.2)

    x = x.mean(dim=1)
    x = Dense(ff_dim, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(forecast_horizon)(x)
    return Model(inputs, outputs)


transformer_model = build_transformer(seq_length, forecast_horizon)

# Train
start_time = time.time()
history_trans = _train_torch(transformer_model, X_train_lstm, y_train)
transformer_time = time.time() - start_time

transformer_pred = _predict_torch(transformer_model, X_test_lstm, verbose=0)

transformer_mae = mean_absolute_error(y_test[:, 0], transformer_pred[:, 0])
transformer_rmse = np.sqrt(mean_squared_error(y_test[:, 0], transformer_pred[:, 0]))

logger.info(f"Transformer MAE: {transformer_mae:.4f}")
logger.info(f"Transformer RMSE: {transformer_rmse:.4f}")
logger.info(f"Transformer training time: {transformer_time:.2f} seconds")

# Code block 5


def tcn_block(inputs, filters, kernel_size=3, dilation_rate=1, dropout=0.2):
    """TCN residual block with dilated convolutions"""
    # Dilated convolution
    conv = Conv1D(filters, kernel_size, dilation_rate=dilation_rate, padding="causal")(
        inputs
    )
    conv = Activation("relu")(conv)
    conv = Dropout(dropout)(conv)
    # Second convolution
    conv = Conv1D(filters, kernel_size, dilation_rate=dilation_rate, padding="causal")(
        conv
    )
    # Residual connection
    if inputs.shape[-1] != filters:
        inputs = Conv1D(filters, 1)(inputs)  # Projection

    output = Add()([inputs, conv])
    output = Activation("relu")(output)
    return output


def build_tcn(seq_length, forecast_horizon, filters=64, num_blocks=3):
    inputs = Input(shape=(seq_length, 1))
    x = inputs
    # Stack TCN blocks with increasing dilation
    for i in range(num_blocks):
        dilation = 2**i
        x = tcn_block(x, filters, dilation_rate=dilation)

    # Global pooling and output
    x = x.mean(dim=1)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(forecast_horizon)(x)
    return Model(inputs, outputs)


tcn_model = build_tcn(seq_length, forecast_horizon)

# Train
start_time = time.time()
history_tcn = _train_torch(tcn_model, X_train_lstm, y_train)
tcn_time = time.time() - start_time

tcn_pred = _predict_torch(tcn_model, X_test_lstm, verbose=0)

tcn_mae = mean_absolute_error(y_test[:, 0], tcn_pred[:, 0])
tcn_rmse = np.sqrt(mean_squared_error(y_test[:, 0], tcn_pred[:, 0]))

logger.info(f"TCN MAE: {tcn_mae:.4f}")
logger.info(f"TCN RMSE: {tcn_rmse:.4f}")
logger.info(f"TCN training time: {tcn_time:.2f} seconds")

# Code block 6
results = {
    "LSTM": {"MAE": lstm_mae, "RMSE": lstm_rmse, "Time": lstm_time},
    "Transformer": {
        "MAE": transformer_mae,
        "RMSE": transformer_rmse,
        "Time": transformer_time,
    },
    "TCN": {"MAE": tcn_mae, "RMSE": tcn_rmse, "Time": tcn_time},
}

# Visualization
fig, axes = plt.subplots(
    1, 3, figsize=tuple(config.get("output", {}).get("figsize", [16, 5]))
)

# MAE
mae_vals = [results[m]["MAE"] for m in results.keys()]
axes[0].bar(
    results.keys(), mae_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8
)
axes[0].set_title("Mean Absolute Error", fontweight="bold")
axes[0].set_ylabel("MAE")
# RMSE
rmse_vals = [results[m]["RMSE"] for m in results.keys()]
axes[1].bar(
    results.keys(), rmse_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8
)
axes[1].set_title("Root Mean Squared Error", fontweight="bold")
axes[1].set_ylabel("RMSE")
# Training Time
time_vals = [results[m]["Time"] for m in results.keys()]
axes[2].bar(
    results.keys(), time_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8
)
axes[2].set_title("Training Time", fontweight="bold")
axes[2].set_ylabel("Seconds")
plt.tight_layout()
plt.savefig("dl_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

logger.info("=== DEEP LEARNING ARCHITECTURE COMPARISON ===")
logger.info(f"{'Model':<15} {'MAE':<12} {'RMSE':<12} {'Time (s)':<12}")
for model, metrics in results.items():
    logger.info(
        f"{model:<15} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f} {metrics['Time']:<12.2f}"
    )

# Code block 7
lstm_model.save("lstm_energy_forecast.h5")
transformer_model.save("transformer_energy_forecast.h5")
tcn_model.save("tcn_energy_forecast.h5")

# Export to ONNX for cross-platform deployment
# import tf2onnx
# onnx_model = tf2onnx.convert.from_keras(tcn_model, ...)

# Code block 8
# Complete code for reproducibility
# See individual code blocks above for full implementation

logger.info("All images generated successfully!")
