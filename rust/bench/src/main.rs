use getting_started_with_load_forecasting_for_power_trading_using_data_analytics_for_energy_markets_core::{apply_weather_impact, generate_base_load_curve};
fn main() { for _ in 0..5000 { let l=generate_base_load_curve(168,1000.,42); let _=apply_weather_impact(&l,82.,65.); } }
