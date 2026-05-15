import logging

logger = logging.getLogger(__name__)

# Extracted code from '07_Energy-Load-Forecasting-Deep-Learning.md'
# Blocks appear in the same order as in the markdown article.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

# Load energy consumption data and aggregate across all MSN codes
data_path = BASE_DIR / "data" / "use_OK.csv"
df = pd.read_csv(data_path)

use_cols = [col for col in df.columns if col.isdigit()]
year_totals = df[use_cols].apply(pd.to_numeric, errors="coerce").sum(axis=0)

ts = pd.Series(
    data=year_totals.values,
    index=pd.to_datetime(year_totals.index, format="%Y"),
).sort_index()

ts = ts.interpolate(method="linear")

logger.info(f"Time series length: {len(ts)}")
logger.info(f"Date range: {ts.index.min()} to {ts.index.max()}")

from sklearn.preprocessing import MinMaxScaler

# Normalize
scaler = MinMaxScaler()
ts_scaled = scaler.fit_transform(ts.values.reshape(-1, 1)).flatten()


# Create sequences
def create_sequences(data, seq_length, forecast_horizon=12):
    X, y = [], []
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length : i + seq_length + forecast_horizon])
    return np.array(X), np.array(y)


seq_length = 24
forecast_horizon = 12

X, y = create_sequences(ts_scaled, seq_length, forecast_horizon)

# Split
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

logger.info(f"Training samples: {len(X_train)}")
logger.info(f"Test samples: {len(X_test)}")

import time

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

tf.random.set_seed(42)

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

lstm_model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# Train
start_time = time.time()
early_stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
history_lstm = lstm_model.fit(
    X_train_lstm,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0,
)
lstm_time = time.time() - start_time

# Predict
lstm_pred = lstm_model.predict(X_test_lstm, verbose=0)

# Evaluate
from sklearn.metrics import mean_absolute_error, mean_squared_error

lstm_mae = mean_absolute_error(y_test[:, 0], lstm_pred[:, 0])
lstm_rmse = np.sqrt(mean_squared_error(y_test[:, 0], lstm_pred[:, 0]))

logger.info(f"LSTM MAE: {lstm_mae:.4f}")
logger.info(f"LSTM RMSE: {lstm_rmse:.4f}")
logger.info(f"LSTM training time: {lstm_time:.2f} seconds")

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Input,
    LayerNormalization,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model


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

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = Dense(ff_dim, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(forecast_horizon)(x)

    return Model(inputs, outputs)


transformer_model = build_transformer(seq_length, forecast_horizon)
transformer_model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# Train
start_time = time.time()
history_trans = transformer_model.fit(
    X_train_lstm,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    ],
    verbose=0,
)
transformer_time = time.time() - start_time

# Predict
transformer_pred = transformer_model.predict(X_test_lstm, verbose=0)

transformer_mae = mean_absolute_error(y_test[:, 0], transformer_pred[:, 0])
transformer_rmse = np.sqrt(mean_squared_error(y_test[:, 0], transformer_pred[:, 0]))

logger.info(f"Transformer MAE: {transformer_mae:.4f}")
logger.info(f"Transformer RMSE: {transformer_rmse:.4f}")
logger.info(f"Transformer training time: {transformer_time:.2f} seconds")

from tensorflow.keras.layers import Activation, Add, Conv1D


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
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(forecast_horizon)(x)

    return Model(inputs, outputs)


tcn_model = build_tcn(seq_length, forecast_horizon)
tcn_model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# Train
start_time = time.time()
history_tcn = tcn_model.fit(
    X_train_lstm,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    ],
    verbose=0,
)
tcn_time = time.time() - start_time

# Predict
tcn_pred = tcn_model.predict(X_test_lstm, verbose=0)

tcn_mae = mean_absolute_error(y_test[:, 0], tcn_pred[:, 0])
tcn_rmse = np.sqrt(mean_squared_error(y_test[:, 0], tcn_pred[:, 0]))

logger.info(f"TCN MAE: {tcn_mae:.4f}")
logger.info(f"TCN RMSE: {tcn_rmse:.4f}")
logger.info(f"TCN training time: {tcn_time:.2f} seconds")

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
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# MAE
mae_vals = [results[m]["MAE"] for m in results]
axes[0].bar(
    results.keys(), mae_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8
)
axes[0].set_title("Mean Absolute Error", fontweight="bold")
axes[0].set_ylabel("MAE")
# RMSE
rmse_vals = [results[m]["RMSE"] for m in results]
axes[1].bar(
    results.keys(), rmse_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8
)
axes[1].set_title("Root Mean Squared Error", fontweight="bold")
axes[1].set_ylabel("RMSE")
# Training Time
time_vals = [results[m]["Time"] for m in results]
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

# Save models for production
lstm_model.save("lstm_energy_forecast.h5")
transformer_model.save("transformer_energy_forecast.h5")
tcn_model.save("tcn_energy_forecast.h5")

# Export to ONNX for cross-platform deployment
# import tf2onnx
# onnx_model = tf2onnx.convert.from_keras(tcn_model, ...)

# Complete code for reproducibility
# See individual code blocks above for full implementation
