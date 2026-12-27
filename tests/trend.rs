use heatwaves::io::date_to_days;
use heatwaves::trend::{
    annual_maxima, mann_kendall, mann_kendall_theil_sen, mann_kendall_theil_sen_xy,
    theil_sen_indexed,
};
use heatwaves::{DailySeries, HeatwaveError};

#[test]
fn monotonic_linear_series_recovers_exact_slope_and_intercept() {
    let inc: Vec<f64> = (0..20).map(|i| 10.0 + 0.25 * i as f64).collect();
    let res = mann_kendall_theil_sen(&inc).expect("increasing trend");
    assert_eq!(res.s_stat, 190.0);
    assert!((res.tau - 1.0).abs() < 1e-12);
    assert!(res.p_value < 1e-6);
    assert!((res.sen_slope - 0.25).abs() < 1e-12);
    assert!((res.intercept - 10.0).abs() < 1e-12);

    let dec: Vec<f64> = (0..20).map(|i| 50.0 - 1.5 * i as f64).collect();
    let res_dec = mann_kendall_theil_sen(&dec).expect("decreasing trend");
    assert_eq!(res_dec.s_stat, -190.0);
    assert!((res_dec.tau + 1.0).abs() < 1e-12);
    assert!(res_dec.p_value < 1e-6);
    assert!((res_dec.sen_slope + 1.5).abs() < 1e-12);
    assert!((res_dec.intercept - 50.0).abs() < 1e-12);
}

#[test]
fn tied_series_applies_exact_variance_correction_and_signed_zero_equivalence() {
    // 7 points with tie groups of sizes 2 (2.0) and 3 (3.0):
    // S = 17, Var(S) = (7*6*19 - (2*1*9 + 3*2*11)) / 18 = 714/18 = 39.666666666666664.
    let vals = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0];
    let mk = mann_kendall(&vals).expect("tied mk");
    assert_eq!(mk.n, 7);
    assert_eq!(mk.s_stat, 17.0);
    assert!((mk.var_s - 39.666666666666664).abs() < 1e-12);
    assert!((mk.z_stat - 2.540429395319823).abs() < 1e-12);
    assert!((mk.p_value - 0.011071644553191887).abs() < 1e-12);

    // -0.0 and +0.0 must be grouped as identical ties.
    let signed_zeros = [-0.0, 0.0, 1.0, 2.0];
    let pos_zeros = [0.0, 0.0, 1.0, 2.0];
    assert_eq!(
        mann_kendall(&signed_zeros).unwrap(),
        mann_kendall(&pos_zeros).unwrap()
    );
}

#[test]
fn trend_masks_nans_preserving_spacing_and_handles_explicit_times() {
    // y = 2.0 + 3.0 * t with index 2 missing (NaN).
    let with_nan = [2.0, 5.0, f64::NAN, 11.0, 14.0, 17.0];
    let res = mann_kendall_theil_sen(&with_nan).expect("trend with NaN");
    assert!((res.sen_slope - 3.0).abs() < 1e-12);
    assert!((res.intercept - 2.0).abs() < 1e-12);

    // Non-uniform years with a missing year gap.
    let years = [2000.0, 2001.0, 2004.0, 2005.0, 2010.0];
    let temps = [30.0, 30.5, 32.0, 32.5, 35.0];
    let res_xy = mann_kendall_theil_sen_xy(&years, &temps).expect("xy trend");
    assert!((res_xy.sen_slope - 0.5).abs() < 1e-12);
    assert!((res_xy.intercept - (30.0 - 0.5 * 2000.0)).abs() < 1e-12);
}

#[test]
fn trend_rejects_short_constant_and_non_finite_inputs() {
    assert!(matches!(
        mann_kendall_theil_sen(&[]),
        Err(HeatwaveError::InsufficientData {
            required: 3,
            actual: 0
        })
    ));
    assert!(matches!(
        mann_kendall_theil_sen(&[1.0, 2.0]),
        Err(HeatwaveError::InsufficientData {
            required: 3,
            actual: 2
        })
    ));
    assert!(matches!(
        mann_kendall_theil_sen(&[1.0, f64::NAN, 2.0]),
        Err(HeatwaveError::InsufficientData {
            required: 3,
            actual: 2
        })
    ));
    // All ties -> InsufficientData.
    assert!(matches!(
        mann_kendall_theil_sen(&[5.0; 10]),
        Err(HeatwaveError::InsufficientData { .. })
    ));
    // Infinity rejected.
    assert!(matches!(
        mann_kendall_theil_sen(&[1.0, 2.0, f64::INFINITY]),
        Err(HeatwaveError::NonFiniteValue { .. })
    ));
    // Extreme slope overflow rejected cleanly.
    assert!(matches!(
        theil_sen_indexed(&[0.0, 1.0, 2.0], &[-f64::MAX, 0.0, f64::MAX]),
        Err(HeatwaveError::NonFiniteValue { field: "slope", .. })
    ));
    // Non-monotonic times rejected.
    assert!(matches!(
        mann_kendall_theil_sen_xy(&[1.0, 1.0, 2.0], &[10.0, 11.0, 12.0]),
        Err(HeatwaveError::InvalidParameter { name: "times", .. })
    ));
}

#[test]
fn annual_maxima_aggregates_finite_t_max_by_year() {
    let d1 = date_to_days(2020, 1, 15).unwrap();
    let d2 = date_to_days(2020, 7, 20).unwrap();
    let d3 = date_to_days(2021, 7, 10).unwrap();
    let d4 = date_to_days(2022, 6, 1).unwrap();
    let d5 = date_to_days(2022, 8, 5).unwrap();

    let series = DailySeries::new(
        vec![d1, d2, d3, d4, d5],
        vec![18.0, 37.5, f64::NAN, 35.0, 39.2],
        vec![5.0, 22.0, 20.0, 20.0, 24.0],
    )
    .unwrap();

    let (years, maxima) = annual_maxima(&series).expect("annual maxima");
    assert_eq!(years, vec![2020, 2022]);
    assert_eq!(maxima, vec![37.5, 39.2]);
}
