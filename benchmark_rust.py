#!/usr/bin/env python3
import time, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT/"src"))
from compute_kernel import generate_base_load_curve
def main():
    l=generate_base_load_curve(168,1000,42); apply_weather_impact(l,82,65)
    t0=time.perf_counter()
    for _ in range(2000 if "generate_base_load_curve"=="cyclical_time_features" else 200):
        l=generate_base_load_curve(168,1000,42); apply_weather_impact(l,82,65)
    py_s=time.perf_counter()-t0
    try:
        import getting_started_with_load_forecasting_for_power_trading_using_data_analytics_for_energy_markets_rs as rs
    except ImportError:
        print("Build: cd rust && maturin develop --release -m py/Cargo.toml"); print(f"Python {py_s:.3f}s"); return
    rs_s=rs.bench_kernel_py()
    print(f"Python {py_s:.3f}s Rust {rs_s:.3f}s speedup {py_s/max(rs_s,1e-9):.1f}x")
    np.testing.assert_allclose(l, np.asarray(rs.apply_weather_impact_py(rs.generate_base_load_curve_py(168,1000,42),82,65))[0] if isinstance(rs.apply_weather_impact_py(rs.generate_base_load_curve_py(168,1000,42),82,65), tuple) else rs.apply_weather_impact_py(rs.generate_base_load_curve_py(168,1000,42),82,65), rtol=0.05)
    print("Correctness: OK")
if __name__=="__main__": main()
