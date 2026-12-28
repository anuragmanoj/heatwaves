use std::io::Cursor;

use heatwaves::ehf::{compute_ehf_series, compute_hwmi, detect_ehf_events};
use heatwaves::evt::fit_pot_gpd;
use heatwaves::io::{date_to_days, parse_iso_date, read_daily_csv};
use heatwaves::stats::{median_in_place, quantile_type7};
use heatwaves::trend::{mann_kendall, theil_sen_indexed};
use heatwaves::{BaselineWindow, DailySeries, HeatwaveError};

#[test]
fn extreme_prefix_overflow_rejected() {
    let start = date_to_days(2000, 1, 1).unwrap();
    let n = 42usize;
    let dates: Vec<i32> = (0..n).map(|i| start + i as i32).collect();
    let mut vals = Vec::with_capacity(n);
    vals.push(f64::MAX);
    vals.push(f64::MAX);
    vals.extend(std::iter::repeat_n(20.0, n - 2));

    let series = DailySeries::new(dates.clone(), vals.clone(), vals).unwrap();
    let baseline = BaselineWindow::new(dates[2], dates[n - 1], 15).unwrap();

    let err = compute_ehf_series(&series, baseline).unwrap_err();
    assert!(
        matches!(
            err,
            HeatwaveError::NonFiniteValue {
                field: "ehf_prefix_sum",
                ..
            }
        ),
        "expected ehf_prefix_sum overflow error, got {err:?}"
    );
}

#[test]
fn finite_ehf_inputs_cannot_emit_infinity() {
    let start = date_to_days(2001, 1, 1).unwrap();
    let n = 33usize;
    let dates: Vec<i32> = (0..n).map(|i| start + i as i32).collect();
    let mut vals = vec![0.0; 30];
    vals.extend_from_slice(&[1e200, 1e200, 1e200]);

    let series = DailySeries::new(dates.clone(), vals.clone(), vals).unwrap();
    let baseline = BaselineWindow::new(dates[0], dates[29], 15).unwrap();

    let err = compute_ehf_series(&series, baseline).unwrap_err();
    assert!(
        matches!(err, HeatwaveError::NonFiniteValue { field: "ehf", .. }),
        "expected finite EHF product guard, got {err:?}"
    );
}

#[test]
fn oversized_date_error_is_bounded() {
    let huge_ascii = "x".repeat(1_000_000);
    let err = parse_iso_date(&huge_ascii).unwrap_err();
    match &err {
        HeatwaveError::InvalidDate { raw } => {
            assert!(
                raw.len() <= 256,
                "retained ASCII diagnostic exceeded 256 bytes: {}",
                raw.len()
            );
            assert!(raw.contains("1000000 bytes"));
        }
        other => panic!("expected InvalidDate, got {other:?}"),
    }
    assert!(err.to_string().len() <= 256);

    let huge_utf8 = "é".repeat(100_000);
    let err_utf8 = parse_iso_date(&huge_utf8).unwrap_err();
    match &err_utf8 {
        HeatwaveError::InvalidDate { raw } => {
            assert!(
                raw.len() <= 256,
                "retained UTF-8 diagnostic exceeded 256 bytes: {}",
                raw.len()
            );
            assert!(raw.contains("200000 bytes"));
        }
        other => panic!("expected InvalidDate, got {other:?}"),
    }
}

#[test]
fn oversized_csv_records_and_cells_are_bounded() {
    let huge_line = format!("date,t_max,t_min\n{},30.0,20.0\n", "a".repeat(1_100_000));
    let err = read_daily_csv(Cursor::new(huge_line.as_bytes())).unwrap_err();
    assert!(matches!(err, HeatwaveError::CsvParseError { line: 2, .. }));

    // Multibyte UTF-8 character straddling the 1 MiB record boundary must return CsvParseError, not IoError.
    let mut utf8_boundary = String::from("date,t_max,t_min\n");
    utf8_boundary.push_str(&"a".repeat(1_048_576));
    utf8_boundary.push_str("é,30.0,20.0\n");
    let err_utf8 = read_daily_csv(Cursor::new(utf8_boundary.as_bytes())).unwrap_err();
    assert!(matches!(
        err_utf8,
        HeatwaveError::CsvParseError { line: 2, .. }
    ));

    let mut unclosed = String::from("date,t_max,t_min\n\"2020-01-01");
    for _ in 0..2000 {
        unclosed.push('\n');
        unclosed.push_str(&"z".repeat(600));
    }
    let err_quoted = read_daily_csv(Cursor::new(unclosed.as_bytes())).unwrap_err();
    assert!(matches!(err_quoted, HeatwaveError::CsvParseError { .. }));

    let bad_num = format!("date,t_max,t_min\n2020-01-01,{},10.0\n", "9".repeat(50_000));
    let err_num = read_daily_csv(Cursor::new(bad_num.as_bytes())).unwrap_err();
    match &err_num {
        HeatwaveError::CsvParseError { detail, .. } => {
            assert!(
                detail.len() <= 256,
                "CSV numeric error detail exceeded 256 bytes: {}",
                detail.len()
            );
        }
        other => panic!("expected CsvParseError, got {other:?}"),
    }
}

#[test]
fn hwmi_magnitude_overflow_and_daily_mean_extremes() {
    let d1 = date_to_days(2000, 7, 1).unwrap();
    let d2 = date_to_days(2001, 7, 1).unwrap();
    let d3 = date_to_days(2002, 7, 1).unwrap();
    let extreme = DailySeries::new(
        vec![d1, d2, d3],
        vec![0.0, 1e-300, 1e308],
        vec![0.0, 0.0, 1e308],
    )
    .unwrap();
    let means = extreme.daily_mean().unwrap();
    assert!(means.iter().all(|m| m.is_finite()));
    assert_eq!(means[2], 1e308);

    let baseline = BaselineWindow::new(d1, d2, 15).unwrap();
    let err = compute_hwmi(&extreme, baseline).unwrap_err();
    assert!(matches!(
        err,
        HeatwaveError::NonFiniteValue {
            field: "hwmi_magnitude",
            ..
        }
    ));
}

#[test]
fn adversarial_malformed_inputs_never_panic() {
    let hostile_dates = [
        "",
        "-",
        "-0000-01-01",
        "0000-02-29",
        "1900-02-29",
        "2024-00-10",
        "2024-13-01",
        "10000-01-01",
        "2020-01-01\0",
        "2020-01-01 ",
        "🔥-01-01",
    ];
    for raw in hostile_dates {
        let _ = parse_iso_date(raw);
    }

    let hostile_csvs = [
        "",
        "\u{feff}date,t_max,t_min\r\n",
        "date,t_max,t_min\n2020-01-01,inf,10\n",
        "date,t_max,t_min\n2020-01-01,10,20\n",
        "date,t_max,t_min\n\"2020-01-01\"extra,20,10\n",
        "date,t_max,t_min\n2020-01-01,20\"0,10\n",
    ];
    for csv in hostile_csvs {
        let _ = read_daily_csv(Cursor::new(csv.as_bytes()));
    }

    let hostile_nums = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
    ];
    let _ = quantile_type7(&hostile_nums, 0.95);
    let _ = quantile_type7(&[1.0, 2.0], f64::NAN);
    let mut copy = hostile_nums.to_vec();
    let _ = median_in_place(&mut copy);
    let _ = fit_pot_gpd(&hostile_nums, 0.0);
    let _ = mann_kendall(&hostile_nums);
    let _ = theil_sen_indexed(&[0.0, 1.0, 2.0], &[f64::MAX, -f64::MAX, f64::MAX]);
    let _ = detect_ehf_events(&[0, 1, 2], &[f64::INFINITY, f64::NAN, 1.0], None);
}
