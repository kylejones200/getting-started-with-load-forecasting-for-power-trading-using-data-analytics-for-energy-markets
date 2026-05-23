//! Base load curve generation and weather impact adjustment.

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn generate_base_load_curve(hours: usize, base_load: f64, seed: u64) -> Vec<f64> {
    let mut rng = Lcg::new(seed);
    let mut out = Vec::with_capacity(hours);
    for t in 0..hours {
        let tf = t as f64;
        let morning_ramp = 0.15 * sigmoid(tf - 6.0);
        let evening_peak = 0.25 * (-((tf - 18.0).powi(2)) / 8.0).exp();
        let night_valley = -0.20 * sigmoid(tf - 22.0);
        let pattern = 1.0 + morning_ramp + evening_peak + night_valley;
        let noise = rng.normal() * 0.02;
        out.push(base_load * (pattern + noise));
    }
    out
}

pub fn apply_weather_impact(load: &[f64], temp: f64, humidity: f64) -> Vec<f64> {
    let temp_factor = 1.0 + 0.015 * (temp - 75.0).max(0.0) + 0.01 * (55.0 - temp).max(0.0);
    let humidity_factor = 1.0 + 0.002 * (humidity - 70.0).max(0.0);
    load.iter().map(|l| l * temp_factor * humidity_factor).collect()
}
