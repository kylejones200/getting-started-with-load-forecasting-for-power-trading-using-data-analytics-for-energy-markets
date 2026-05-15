"""
Load Forecasting for Power Trading
Predicting electricity demand patterns for profitable market positioning
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signalplot
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as _f:
        import yaml as _yaml

        return _yaml.safe_load(_f) or {}


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
np.random.seed(42)
signalplot.apply(font_family="serif")


def generate_base_load_curve(hours: int = 24, base_load: float = 1000) -> np.ndarray:
    """Generate realistic hourly load pattern"""
    t = np.arange(hours)
    morning_ramp = 0.15 * (1 / (1 + np.exp(-(t - 6))))
    evening_peak = 0.25 * np.exp(-((t - 18) ** 2) / 8)
    night_valley = -0.20 * (1 / (1 + np.exp(-(t - 22))))
    pattern = 1 + morning_ramp + evening_peak + night_valley
    noise = np.random.randn(hours) * 0.02
    return base_load * (pattern + noise)


def apply_weather_impact(load: np.ndarray, temp: float, humidity: float) -> np.ndarray:
    """Adjust load based on temperature and humidity"""
    temp_factor = 1 + 0.015 * max(0, temp - 75) + 0.01 * max(0, 55 - temp)
    humidity_factor = 1 + 0.002 * max(0, humidity - 70)
    return load * temp_factor * humidity_factor


def generate_weekly_forecast(base_load: float = 1000) -> pd.DataFrame:
    """Generate week-ahead load forecast"""
    hours = 24 * 7
    load = []

    for day in range(7):
        is_weekend = day >= 5
        daily_base = base_load * (0.85 if is_weekend else 1.0)
        daily_load = generate_base_load_curve(24, daily_base)
        load.extend(daily_load)

    dates = pd.date_range("2025-01-01", periods=hours, freq="h")
    return pd.DataFrame({"datetime": dates, "load": load})


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features for ML forecasting"""
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["temp"] = (
        75 + 15 * np.sin(df["hour"] / 24 * 2 * np.pi) + np.random.randn(len(df)) * 5
    )
    df["humidity"] = (
        60 + 20 * np.cos(df["hour"] / 24 * 2 * np.pi) + np.random.randn(len(df)) * 10
    )
    df["lag_24h"] = df["load"].shift(24)
    df["lag_168h"] = df["load"].shift(168)
    return df.dropna()


def forecast_with_ml(df: pd.DataFrame) -> tuple[float, float]:
    """Train gradient boosting model for load forecasting"""
    df = create_features(df)

    feature_cols = [
        "hour",
        "day_of_week",
        "is_weekend",
        "temp",
        "humidity",
        "lag_24h",
        "lag_168h",
    ]
    X = df[feature_cols]
    y = df["load"]

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    return mae, mape


def analyze_load_curve(plot: bool = False):
    """Visualize typical daily load patterns"""
    weekday_load = generate_base_load_curve(24, 1000)
    weekend_load = generate_base_load_curve(24, 850)

    if plot:
        fig, axes = plt.subplots(
            1, 2, figsize=tuple(config.get("output", {}).get("figsize", [10, 3]))
        )

        hours = range(24)
        axes[0].plot(
            hours, weekday_load, linewidth=1.5, color="#2c3e50", label="Weekday"
        )
        axes[0].plot(
            hours,
            weekend_load,
            linewidth=1.5,
            color="#e74c3c",
            linestyle="--",
            label="Weekend",
        )
        axes[0].set_xlabel("Hour")
        axes[0].set_ylabel("Load (MW)")
        axes[0].set_title("Daily Load Patterns")
        axes[0].legend(frameon=False)
        axes[0].set_xticks([0, 6, 12, 18, 24])

        load_factor_weekday = weekday_load / weekday_load.max()
        load_factor_weekend = weekend_load / weekend_load.max()
        axes[1].plot(hours, load_factor_weekday, linewidth=1.5, color="#2c3e50")
        axes[1].plot(
            hours, load_factor_weekend, linewidth=1.5, color="#e74c3c", linestyle="--"
        )
        axes[1].set_xlabel("Hour")
        axes[1].set_ylabel("Load Factor")
        axes[1].set_title("Normalized Load Factor")
        axes[1].set_xticks([0, 6, 12, 18, 24])
        axes[1].axhline(0.8, color="gray", linestyle=":", linewidth=0.8)

        signalplot.save("load_daily_patterns.png")

    logger.info("\nDaily Load Analysis")
    logger.info(f"Weekday peak: {weekday_load.max():.0f} MW")
    logger.info(f"Weekend peak: {weekend_load.max():.0f} MW")
    logger.info(
        f"Weekend reduction: {(1 - weekend_load.max() / weekday_load.max()) * 100:.1f}%"
    )


def analyze_weather_impact(plot: bool = False):
    """Visualize weather effects on load"""
    base_load = generate_base_load_curve(24, 1000)
    normal_day = apply_weather_impact(base_load, 75, 50)
    hot_humid = apply_weather_impact(base_load, 98, 75)
    cold_day = apply_weather_impact(base_load, 35, 40)

    if plot:
        fig, ax = plt.subplots(figsize=(10, 4))

        hours = range(24)
        ax.plot(
            hours,
            normal_day,
            linewidth=1.5,
            color="#27ae60",
            label="Normal (75°F, 50%)",
        )
        ax.plot(
            hours,
            hot_humid,
            linewidth=1.5,
            color="#e74c3c",
            label="Hot/Humid (98°F, 75%)",
        )
        ax.plot(
            hours, cold_day, linewidth=1.5, color="#3498db", label="Cold (35°F, 40%)"
        )
        ax.set_xlabel("Hour")
        ax.set_ylabel("Load (MW)")
        ax.set_title("Weather Impact on Hourly Load")
        ax.legend(frameon=False)
        ax.set_xticks([0, 6, 12, 18, 24])

        signalplot.save("load_weather_impact.png")

    logger.info("\nWeather Impact Analysis")
    logger.info(f"Normal day peak: {normal_day.max():.0f} MW")
    logger.info(
        f"Hot/humid peak: {hot_humid.max():.0f} MW (+{(hot_humid.max() / normal_day.max() - 1) * 100:.1f}%)"
    )
    logger.info(
        f"Cold day peak: {cold_day.max():.0f} MW (+{(cold_day.max() / normal_day.max() - 1) * 100:.1f}%)"
    )


def analyze_weekly_patterns(plot: bool = False):
    """Visualize week-ahead forecast"""
    df = generate_weekly_forecast(1000)

    if plot:
        fig, ax = plt.subplots(figsize=(10, 4))

        colors = ["#2c3e50"] * 5 + ["#95a5a6"] * 2
        for day in range(7):
            day_data = df.iloc[day * 24 : (day + 1) * 24]
            ax.plot(
                range(day * 24, (day + 1) * 24),
                day_data["load"].values,
                color=colors[day],
                linewidth=1,
                alpha=0.8,
            )

        ax.axvline(5 * 24, color="gray", linestyle=":", linewidth=0.8)
        ax.set_xlabel("Hour of Week")
        ax.set_ylabel("Load (MW)")
        ax.set_title("Week-Ahead Load Forecast")
        ax.text(
            2.5 * 24,
            df["load"].max() * 0.95,
            "Weekdays",
            ha="center",
            fontsize=9,
            color="#2c3e50",
        )
        ax.text(
            6 * 24,
            df["load"].max() * 0.95,
            "Weekend",
            ha="center",
            fontsize=9,
            color="#95a5a6",
        )

        signalplot.save("load_weekly_forecast.png")

    weekday_avg = df.iloc[:120]["load"].mean()
    weekend_avg = df.iloc[120:]["load"].mean()
    logger.info("\nWeekly Pattern Analysis")
    logger.info(f"Weekday average: {weekday_avg:.0f} MW")
    logger.info(f"Weekend average: {weekend_avg:.0f} MW")
    logger.info(f"Weekend drop: {(1 - weekend_avg / weekday_avg) * 100:.1f}%")


def analyze_ml_forecast():
    """Evaluate machine learning forecast accuracy"""
    df = generate_weekly_forecast(1000)
    df_extended = pd.concat([df] * 4, ignore_index=True)
    df_extended["datetime"] = pd.date_range(
        "2025-01-01", periods=len(df_extended), freq="h"
    )

    mae, mape = forecast_with_ml(df_extended)

    logger.info("\nMachine Learning Forecast")
    logger.info(f"MAE: {mae:.1f} MW")
    logger.info(f"MAPE: {mape * 100:.2f}%")
    logger.error(f"Typical forecast error: {mape * 100:.1f}%", exc_info=True)


def main():
    logger.info("\nLoad Forecasting for Power Trading\n")

    analyze_load_curve()
    analyze_weather_impact()
    analyze_weekly_patterns()
    analyze_ml_forecast()

    logger.info(
        "\nOutputs: load_daily_patterns.png, load_weather_impact.png, load_weekly_forecast.png\n"
    )


if __name__ == "__main__":
    main()
