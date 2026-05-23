import numpy as np

def generate_base_load_curve(hours=24, base_load=1000.0, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    morning = 0.15 / (1 + np.exp(-(t - 6)))
    evening = 0.25 * np.exp(-((t - 18) ** 2) / 8)
    night = -0.20 / (1 + np.exp(-(t - 22)))
    pattern = 1 + morning + evening + night
    return base_load * (pattern + rng.normal(0, 0.02, hours))

def apply_weather_impact(load, temp, humidity):
    load = np.asarray(load, dtype=float)
    tf = 1 + 0.015 * max(0, temp - 75) + 0.01 * max(0, 55 - temp)
    hf = 1 + 0.002 * max(0, humidity - 70)
    return load * tf * hf
