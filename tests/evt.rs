use heatwaves::evt::{extract_exceedances, fit_gpd_exceedances, fit_pot_gpd, gpd_log_likelihood};
use heatwaves::HeatwaveError;

fn xorshift64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    // Uniform in (0, 1) strictly bounded away from 0 and 1 (52 integer bits + exact 0.5).
    ((v >> 12) as f64 + 0.5) / ((1_u64 << 52) as f64)
}

fn sample_gpd(n: usize, sigma: f64, xi: f64, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u = xorshift64(&mut state);
        let y = if xi.abs() < 1e-12 {
            -sigma * u.ln()
        } else {
            (sigma / xi) * (u.powf(-xi) - 1.0)
        };
        out.push(y);
    }
    out
}

#[test]
fn gpd_log_likelihood_is_smooth_near_zero_and_enforces_support() {
    let exc = vec![0.4, 1.1, 2.3, 3.8, 0.9, 1.7, 5.2, 0.2, 2.9, 1.4];
    let ll_zero = gpd_log_likelihood(&exc, 2.0, 0.0).expect("exponential ll");
    let ll_pos = gpd_log_likelihood(&exc, 2.0, 1e-8).expect("small +xi ll");
    let ll_neg = gpd_log_likelihood(&exc, 2.0, -1e-8).expect("small -xi ll");
    let ll_above = gpd_log_likelihood(&exc, 2.0, 1.01e-7).expect("general +xi ll");
    let ll_below = gpd_log_likelihood(&exc, 2.0, 0.99e-7).expect("taylor +xi ll");

    assert!((ll_pos - ll_zero).abs() < 1e-6);
    assert!((ll_neg - ll_zero).abs() < 1e-6);
    assert!((ll_above - ll_below).abs() < 1e-6);

    // Violating support 1 + xi * max_y / sigma <= 0 (max_y = 5.2, sigma = 2.0 -> xi <= -0.3846).
    assert!(gpd_log_likelihood(&exc, 2.0, -0.40).is_none());
    assert!(gpd_log_likelihood(&exc, 0.0, 0.1).is_none());
    assert!(gpd_log_likelihood(&exc, 2.0, -1.0).is_none());

    // Extreme exceedance at xi = 0 must not overflow z * z.
    let extreme_ll = gpd_log_likelihood(&[1e200], 1.0, 0.0).expect("finite exponential ll");
    assert_eq!(extreme_ll, -1e200);
}

#[test]
fn gpd_mle_recovers_positive_zero_and_negative_shape_regimes() {
    // Heavy-tailed GPD: xi = 0.25, sigma = 2.0.
    let heavy_y = sample_gpd(4000, 2.0, 0.25, 0xA11C_E101);
    let threshold = 30.0;
    let mut series: Vec<f64> = vec![20.0, 25.0, f64::NAN, 29.5];
    series.extend(heavy_y.iter().map(|&y| threshold + y));

    let heavy_fit = fit_pot_gpd(&series, threshold).expect("heavy GPD fit");
    assert_eq!(heavy_fit.n_exceedances, 4000);
    assert_eq!(heavy_fit.threshold, threshold);
    assert!(
        (heavy_fit.xi - 0.25).abs() < 0.06,
        "expected xi ~ 0.25, got {}",
        heavy_fit.xi
    );
    assert!(
        (heavy_fit.sigma - 2.0).abs() < 0.15,
        "expected sigma ~ 2.0, got {}",
        heavy_fit.sigma
    );

    // Exponential limit: xi = 0.0, sigma = 3.5.
    let exp_y = sample_gpd(4000, 3.5, 0.0, 0xB22D_F202);
    let exp_fit = fit_gpd_exceedances(&exp_y, 0.0).expect("exponential GPD fit");
    assert!(
        exp_fit.xi.abs() < 0.05,
        "expected xi ~ 0.0, got {}",
        exp_fit.xi
    );
    assert!(
        (exp_fit.sigma - 3.5).abs() < 0.18,
        "expected sigma ~ 3.5, got {}",
        exp_fit.sigma
    );

    // Bounded upper tail: xi = -0.25, sigma = 4.0.
    let bounded_y = sample_gpd(4000, 4.0, -0.25, 0xC33E_0303);
    let max_y = bounded_y.iter().copied().fold(0.0_f64, f64::max);
    let bounded_fit = fit_gpd_exceedances(&bounded_y, 35.0).expect("bounded GPD fit");
    assert!(
        (bounded_fit.xi + 0.25).abs() < 0.05,
        "expected xi ~ -0.25, got {}",
        bounded_fit.xi
    );
    assert!(
        (bounded_fit.sigma - 4.0).abs() < 0.18,
        "expected sigma ~ 4.0, got {}",
        bounded_fit.sigma
    );
    assert!(1.0 + bounded_fit.xi * max_y / bounded_fit.sigma > 0.0);
}

#[test]
fn pot_gpd_rejects_insufficient_or_degenerate_inputs() {
    // k = 9 < 10 -> ConvergenceFailed.
    let nine = vec![31.0, 32.0, 33.5, 34.0, 31.2, 35.0, 36.1, 32.8, 33.0];
    assert!(matches!(
        fit_pot_gpd(&nine, 30.0),
        Err(HeatwaveError::ConvergenceFailed { .. })
    ));

    // All exceedances identical (zero variance) -> ConvergenceFailed.
    let flat = vec![1.5; 20];
    assert!(matches!(
        fit_gpd_exceedances(&flat, 30.0),
        Err(HeatwaveError::ConvergenceFailed { .. })
    ));

    // Non-positive exceedance passed directly -> ConvergenceFailed.
    let mut bad_exc = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    bad_exc[3] = 0.0;
    assert!(matches!(
        fit_gpd_exceedances(&bad_exc, 30.0),
        Err(HeatwaveError::ConvergenceFailed { .. })
    ));

    // Non-finite inputs rejected cleanly.
    assert!(matches!(
        extract_exceedances(&[31.0, f64::INFINITY], 30.0),
        Err(HeatwaveError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        extract_exceedances(&[31.0, 32.0], f64::NAN),
        Err(HeatwaveError::InvalidParameter {
            name: "threshold",
            ..
        })
    ));
}
