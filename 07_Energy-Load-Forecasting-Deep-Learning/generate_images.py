#!/usr/bin/env python3
"""
Generated script to create Tufte-style visualizations
"""
import logging


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / 'config.yaml'
    if not config_path.exists():
        return {}
    with open(config_path) as _f:
        import yaml as _yaml
        return _yaml.safe_load(_f) or {}

logger = logging.getLogger(__name__)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Set random seeds
np.random.seed(config.get('data', {}).get('seed', 42))
try:
    import tensorflow as tf
    tf.random.set_seed(42)
except ImportError:
    tf = None
except Exception:
    pass

# Tufte-style configuration
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Palatino', 'Times New Roman', 'Times'],
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'normal',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.5,
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#333333',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'text.color': '#333333',
    'axes.grid': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

images_dir = Path("images")
images_dir.mkdir(exist_ok=True)

# Update all savefig calls to use images_dir
import matplotlib.pyplot as plt
original_savefig = plt.savefig

def savefig_tufte(filename, **kwargs):
    """Wrapper to save figures in images directory with Tufte style"""
    if not str(filename).startswith('/') and not str(filename).startswith('images/'):
        filename = images_dir / filename
    original_savefig(filename, **kwargs)
    logger.info(f"Saved: {filename}")

plt.savefig = savefig_tufte

# Code blocks from article

# Code block 1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Palatino', 'Times New Roman', 'Times'],
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'normal',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.5,
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#333333',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'text.color': '#333333',
    'axes.grid': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Load energy consumption data
data_path = Path("../../geospatial/datasets/use_OK.csv")
df = pd.read_csv(data_path)

use_cols = [col for col in df.columns if col.isdigit()]
df_long = df.melt(
    id_vars=['State', 'MSN'],
    value_vars=use_cols,
    var_name='Year',
    value_name='Value'
)

df_long['Year'] = pd.to_datetime(df_long['Year'], format='%Y')
df_long = df_long.sort_values('Year')

total_use = df_long[df_long['MSN'].str.contains('TOT', na=False)].copy()
total_use = total_use.groupby('Year')['Value'].sum().reset_index()
total_use = total_use[total_use['Value'].notna() & (total_use['Value'] > 0)]

ts = total_use.set_index('Year')['Value']
ts = ts.interpolate(method='linear').sort_index()

logger.info(f"Time series length: {len(ts)}")
logger.info(f"Date range: {ts.index.min()} to {ts.index.max()}")



# Code block 2
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
ts_scaled = scaler.fit_transform(ts.values.reshape(-1, 1)).flatten()

def create_sequences(data, seq_length, forecast_horizon=12):
    X, y = [], []
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length:i+seq_length+forecast_horizon])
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
try:
    import tensorflow as tf
except ImportError:
    tf = None
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import time

if tf is not None:
        tf.random.set_seed(42)

# Reshape for LSTM
X_train_lstm = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_lstm = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build LSTM model
lstm_model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(seq_length, 1)),
    Dropout(0.2),
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(forecast_horizon)
])

lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train
start_time = time.time()
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
history_lstm = lstm_model.fit(
    X_train_lstm, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0
)
lstm_time = time.time() - start_time

lstm_pred = lstm_model.predict(X_test_lstm, verbose=0)

# Evaluate
from sklearn.metrics import mean_absolute_error, mean_squared_error

lstm_mae = mean_absolute_error(y_test[:, 0], lstm_pred[:, 0])
lstm_rmse = np.sqrt(mean_squared_error(y_test[:, 0], lstm_pred[:, 0]))

logger.info(f"LSTM MAE: {lstm_mae:.4f}")
logger.info(f"LSTM RMSE: {lstm_rmse:.4f}")
logger.info(f"LSTM training time: {lstm_time:.2f} seconds")



# Code block 4
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dense, Input, Dropout
from tensorflow.keras.models import Model

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    attention = MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    attention = Dropout(dropout)(attention)
    attention = LayerNormalization(epsilon=1e-6)(inputs + attention)
    
    ffn = Dense(ff_dim, activation="relu")(attention)
    ffn = Dense(inputs.shape[-1])(ffn)
    ffn = Dropout(dropout)(ffn)
    outputs = LayerNormalization(epsilon=1e-6)(attention + ffn)
    return outputs

def build_transformer(seq_length, forecast_horizon, head_size=64, num_heads=4, ff_dim=128, num_layers=2):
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
transformer_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train
start_time = time.time()
history_trans = transformer_model.fit(
    X_train_lstm, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)],
    verbose=0
)
transformer_time = time.time() - start_time

transformer_pred = transformer_model.predict(X_test_lstm, verbose=0)

transformer_mae = mean_absolute_error(y_test[:, 0], transformer_pred[:, 0])
transformer_rmse = np.sqrt(mean_squared_error(y_test[:, 0], transformer_pred[:, 0]))

logger.info(f"Transformer MAE: {transformer_mae:.4f}")
logger.info(f"Transformer RMSE: {transformer_rmse:.4f}")
logger.info(f"Transformer training time: {transformer_time:.2f} seconds")



# Code block 5
from tensorflow.keras.layers import Conv1D, Add, Activation
import yaml

def tcn_block(inputs, filters, kernel_size=3, dilation_rate=1, dropout=0.2):
    """TCN residual block with dilated convolutions"""
    # Dilated convolution
    conv = Conv1D(filters, kernel_size, dilation_rate=dilation_rate, padding='causal')(inputs)
    conv = Activation('relu')(conv)
    conv = Dropout(dropout)(conv)
    
    # Second convolution
    conv = Conv1D(filters, kernel_size, dilation_rate=dilation_rate, padding='causal')(conv)
    
    # Residual connection
    if inputs.shape[-1] != filters:
        inputs = Conv1D(filters, 1)(inputs)  # Projection
    
    output = Add()([inputs, conv])
    output = Activation('relu')(output)
    return output

def build_tcn(seq_length, forecast_horizon, filters=64, num_blocks=3):
    inputs = Input(shape=(seq_length, 1))
    x = inputs
    
    # Stack TCN blocks with increasing dilation
    for i in range(num_blocks):
        dilation = 2 ** i
        x = tcn_block(x, filters, dilation_rate=dilation)
    
    # Global pooling and output
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    outputs = Dense(forecast_horizon)(x)
    
    return Model(inputs, outputs)

tcn_model = build_tcn(seq_length, forecast_horizon)
tcn_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train
start_time = time.time()
history_tcn = tcn_model.fit(
    X_train_lstm, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)],
    verbose=0
)
tcn_time = time.time() - start_time

tcn_pred = tcn_model.predict(X_test_lstm, verbose=0)

tcn_mae = mean_absolute_error(y_test[:, 0], tcn_pred[:, 0])
tcn_rmse = np.sqrt(mean_squared_error(y_test[:, 0], tcn_pred[:, 0]))

logger.info(f"TCN MAE: {tcn_mae:.4f}")
logger.info(f"TCN RMSE: {tcn_rmse:.4f}")
logger.info(f"TCN training time: {tcn_time:.2f} seconds")



# Code block 6
results = {
    'LSTM': {'MAE': lstm_mae, 'RMSE': lstm_rmse, 'Time': lstm_time},
    'Transformer': {'MAE': transformer_mae, 'RMSE': transformer_rmse, 'Time': transformer_time},
    'TCN': {'MAE': tcn_mae, 'RMSE': tcn_rmse, 'Time': tcn_time}
}

# Visualization
fig, axes = plt.subplots(1, 3, figsize=tuple(config.get('output', {}).get('figsize', [16, 5])))

# MAE
mae_vals = [results[m]['MAE'] for m in results.keys()]
axes[0].bar(results.keys(), mae_vals, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
axes[0].set_title('Mean Absolute Error', fontweight='bold')
axes[0].set_ylabel('MAE')
# RMSE
rmse_vals = [results[m]['RMSE'] for m in results.keys()]
axes[1].bar(results.keys(), rmse_vals, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
axes[1].set_title('Root Mean Squared Error', fontweight='bold')
axes[1].set_ylabel('RMSE')
# Training Time
time_vals = [results[m]['Time'] for m in results.keys()]
axes[2].bar(results.keys(), time_vals, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
axes[2].set_title('Training Time', fontweight='bold')
axes[2].set_ylabel('Seconds')
plt.tight_layout()
plt.savefig('dl_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

logger.info("\n" + "="*60)
logger.info("DEEP LEARNING ARCHITECTURE COMPARISON")
logger.info("="*60)
logger.info(f"{'Model':<15} {'MAE':<12} {'RMSE':<12} {'Time (s)':<12}")
logger.info("-"*60)
for model, metrics in results.items():
    logger.info(f"{model:<15} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f} {metrics['Time']:<12.2f}")



# Code block 7
lstm_model.save('lstm_energy_forecast.h5')
transformer_model.save('transformer_energy_forecast.h5')
tcn_model.save('tcn_energy_forecast.h5')

# Export to ONNX for cross-platform deployment
# import tf2onnx
# onnx_model = tf2onnx.convert.from_keras(tcn_model, ...)



# Code block 8
# Complete code for reproducibility
# See individual code blocks above for full implementation



logger.info("All images generated successfully!")
