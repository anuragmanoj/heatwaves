use heatwaves::io::date_to_days;
use heatwaves::stats::{
    calendar_window_quantiles, erfc, median_in_place, nelder_mead, normal_cdf, quantile_type7,
    quantile_type7_sorted, NelderMeadConfig,
};
use heatwaves::{BaselineWindow, HeatwaveError};

#[test]
fn quantile_type7_matches_linear_interpolation() {
    let data = [10.0, 20.0, 30.0, 40.0, 50.0];
    assert!((quantile_type7(&data, 0.0).unwrap() - 10.0).abs() < 1e-12);
    assert!((quantile_type7(&data, 0.25).unwrap() - 20.0).abs() < 1e-12);
    assert!((quantile_type7(&data, 0.5).unwrap() - 30.0).abs() < 1e-12);
    assert!((quantile_type7(&data, 0.75).unwrap() - 40.0).abs() < 1e-12);
    assert!((quantile_type7(&data, 0.90).unwrap() - 46.0).abs() < 1e-12);
    assert!((quantile_type7(&data, 0.95).unwrap() - 48.0).abs() < 1e-12);
    assert!((quantile_type7(&data, 1.0).unwrap() - 50.0).abs() < 1e-12);

    // Unsorted with NaNs ignored.
    let noisy = [40.0, f64::NAN, 10.0, 50.0, f64::NAN, 20.0, 30.0];
    assert!((quantile_type7(&noisy, 0.95).unwrap() - 48.0).abs() < 1e-12);

    // Singleton slice.
    assert!((quantile_type7(&[42.5], 0.37).unwrap() - 42.5).abs() < 1e-12);

    // Invalid inputs rejected.
    assert!(matches!(
        quantile_type7(&[], 0.5),
        Err(HeatwaveError::InsufficientData { .. })
    ));
    assert!(matches!(
        quantile_type7(&[f64::NAN, f64::NAN], 0.5),
        Err(HeatwaveError::InsufficientData { .. })
    ));
    assert!(matches!(
        quantile_type7(&[1.0, f64::INFINITY], 0.5),
        Err(HeatwaveError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        quantile_type7(&[1.0, 2.0], -0.01),
        Err(HeatwaveError::InvalidParameter { name: "p", .. })
    ));
    assert!(matches!(
        quantile_type7_sorted(&[1.0, 2.0], 1.01),
        Err(HeatwaveError::InvalidParameter { name: "p", .. })
    ));

    // Overflow-safe interpolation across extreme opposite-sign endpoints.
    assert_eq!(quantile_type7(&[-f64::MAX, f64::MAX], 0.5).unwrap(), 0.0);
}

#[test]
fn median_in_place_handles_odd_even_and_errors() {
    let mut odd = [9.0, 1.0, 5.0, 3.0, 7.0];
    assert!((median_in_place(&mut odd).unwrap() - 5.0).abs() < 1e-12);

    let mut even = [8.0, 2.0, 6.0, 4.0];
    assert!((median_in_place(&mut even).unwrap() - 5.0).abs() < 1e-12);

    let mut extreme = [f64::MAX, f64::MAX];
    assert_eq!(median_in_place(&mut extreme).unwrap(), f64::MAX);

    let mut single = [-3.25];
    assert!((median_in_place(&mut single).unwrap() + 3.25).abs() < 1e-12);

    assert!(matches!(
        median_in_place(&mut []),
        Err(HeatwaveError::InsufficientData { .. })
    ));
    assert!(matches!(
        median_in_place(&mut [1.0, f64::NAN]),
        Err(HeatwaveError::NonFiniteValue { .. })
    ));
}

#[test]
fn calendar_window_quantiles_wraps_year_boundary() {
    // 2020 is a leap year (366 days), 2021 has 365 days.
    let start = date_to_days(2020, 1, 1).unwrap();
    let end = date_to_days(2021, 12, 31).unwrap();
    let mut dates = Vec::new();
    let mut vals = Vec::new();
    for d in start..=end {
        dates.push(d);
        let (_, m, _) = heatwaves::io::days_to_date(d);
        // Distinct winter (Dec/Jan = 10.0) vs summer (Jul = 35.0) signal.
        let v = match m {
            12 | 1 => 10.0,
            7 => 35.0,
            _ => 20.0,
        };
        vals.push(v);
    }
    let baseline = BaselineWindow::with_default_window(start, end).unwrap();
    let q90 = calendar_window_quantiles(&dates, &vals, baseline, 0.90).unwrap();

    // Jan 1 (slot 0) window spans Dec 17..Jan 16 -> all 10.0 across both years.
    assert!((q90[0] - 10.0).abs() < 1e-12);
    // Dec 31 (slot 365) window spans Dec 16..Jan 15 -> all 10.0.
    assert!((q90[365] - 10.0).abs() < 1e-12);
    // Jul 15 (leap offset 182 + 14 = 196) window stays inside July -> 35.0.
    assert!((q90[196] - 35.0).abs() < 1e-12);
    // All 366 slots populated for a full multi-year baseline.
    assert!(q90.iter().all(|v| v.is_finite()));

    // Empty baseline overlap returns InsufficientData.
    let empty_base = BaselineWindow::with_default_window(end + 10, end + 40).unwrap();
    assert!(matches!(
        calendar_window_quantiles(&dates, &vals, empty_base, 0.90),
        Err(HeatwaveError::InsufficientData { .. })
    ));
}

#[test]
fn erfc_and_normal_cdf_high_precision() {
    let refs = [
        (-4.0, 1.999999984582742_f64),
        (-1.959963984540054, 1.9944254033192157),
        (-1.0, 1.8427007929497148),
        (0.0, 1.0),
        (0.5, 0.4795001221869535),
        (1.0, 0.15729920705028516),
        (1.5, 0.033894853524689274),
        (1.500001, 0.033894734594578445),
        (2.0, 0.0046777349810472645),
        (3.5, 7.43098372341413e-07),
        (6.0, 2.1519736712498913e-17),
    ];

    for (x, expected) in refs {
        let got = erfc(x);
        let rel_err = (got - expected).abs() / expected.max(1e-30);
        assert!(
            rel_err < 1e-13,
            "erfc({x}) mismatch: got={got}, expected={expected}, rel_err={rel_err}"
        );
    }

    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
    assert!((normal_cdf(1.959963984540054) - 0.975).abs() < 1e-13);
    assert!((normal_cdf(-1.959963984540054) - 0.025).abs() < 1e-13);
    assert_eq!(erfc(28.0), 0.0);
    assert_eq!(erfc(f64::INFINITY), 0.0);
    assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
    assert!(erfc(f64::NAN).is_nan());
}

#[test]
fn nelder_mead_minimizes_rosenbrock_and_enforces_constraints() {
    let cfg = NelderMeadConfig::default();

    // 2D Rosenbrock function minimum at (1.0, 1.0).
    let res = nelder_mead(&[-1.2, 1.0], &[0.5, 0.5], cfg, |p| {
        let a = 1.0 - p[0];
        let b = p[1] - p[0] * p[0];
        a * a + 100.0 * b * b
    })
    .expect("rosenbrock convergence");
    assert!(res.converged);
    assert!((res.params[0] - 1.0).abs() < 1e-5);
    assert!((res.params[1] - 1.0).abs() < 1e-5);
    assert!(res.value < 1e-10);

    // Barrier-constrained quadratic minimum at (2.0, 3.0) with constraint x >= 1.5.
    let constrained = nelder_mead(&[2.5, 0.0], &[0.4, 0.4], cfg, |p| {
        if p[0] < 1.5 {
            f64::INFINITY
        } else {
            (p[0] - 2.0).powi(2) + (p[1] - 3.0).powi(2)
        }
    })
    .expect("constrained quadratic");
    assert!(constrained.converged);
    assert!((constrained.params[0] - 2.0).abs() < 1e-6);
    assert!((constrained.params[1] - 3.0).abs() < 1e-6);

    // All-infeasible simplex fails cleanly.
    assert!(matches!(
        nelder_mead(&[0.0], &[0.1], cfg, |_| f64::INFINITY),
        Err(HeatwaveError::ConvergenceFailed { .. })
    ));

    // Invalid parameters rejected.
    assert!(matches!(
        nelder_mead(&[], &[], cfg, |_| 0.0),
        Err(HeatwaveError::InvalidParameter {
            name: "initial",
            ..
        })
    ));
    assert!(matches!(
        nelder_mead(&[0.0], &[0.0], cfg, |_| 0.0),
        Err(HeatwaveError::InvalidParameter { name: "steps", .. })
    ));
    assert!(matches!(
        nelder_mead(&[f64::MAX], &[f64::MAX], cfg, |_| 0.0),
        Err(HeatwaveError::InvalidParameter { name: "steps", .. })
    ));
    assert!(matches!(
        nelder_mead(&[1e20], &[1.0], cfg, |_| 0.0),
        Err(HeatwaveError::InvalidParameter { name: "steps", .. })
    ));
}
