use std::io::Cursor;

use heatwaves::io::{
    calendar_day_366, date_to_days, days_to_date, format_iso_date, parse_iso_date, read_daily_csv,
    write_daily_csv,
};
use heatwaves::{BaselineWindow, DailySeries, HeatwaveError};

#[test]
fn daily_series_enforces_invariants() {
    let ok = DailySeries::new(
        vec![0, 1, 2],
        vec![30.0, f64::NAN, 32.0],
        vec![20.0, 18.0, f64::NAN],
    )
    .expect("valid series with NaNs");
    assert_eq!(ok.len(), 3);
    assert!(!ok.is_empty());

    let means = ok.daily_mean().expect("daily mean");
    assert!((means[0] - 25.0).abs() < 1e-12);
    assert!(means[1].is_nan());
    assert!(means[2].is_nan());

    let empty = DailySeries::new(vec![], vec![], vec![]).expect("empty series allowed");
    assert!(empty.is_empty());

    assert!(matches!(
        DailySeries::new(vec![0, 1], vec![30.0], vec![20.0, 21.0]),
        Err(HeatwaveError::LengthMismatch { .. })
    ));
    assert!(matches!(
        DailySeries::new(vec![5, 5], vec![30.0, 31.0], vec![20.0, 21.0]),
        Err(HeatwaveError::NonMonotonicDates { index: 1, .. })
    ));
    assert!(matches!(
        DailySeries::new(vec![5, 4], vec![30.0, 31.0], vec![20.0, 21.0]),
        Err(HeatwaveError::NonMonotonicDates { index: 1, .. })
    ));
    assert!(matches!(
        DailySeries::new(vec![0], vec![19.5], vec![20.0]),
        Err(HeatwaveError::InvertedTemperature { index: 0, .. })
    ));
    assert!(matches!(
        DailySeries::new(vec![0], vec![f64::INFINITY], vec![20.0]),
        Err(HeatwaveError::NonFiniteValue {
            index: 0,
            field: "t_max"
        })
    ));
    assert!(matches!(
        DailySeries::new(vec![0], vec![25.0], vec![f64::NEG_INFINITY]),
        Err(HeatwaveError::NonFiniteValue {
            index: 0,
            field: "t_min"
        })
    ));
}

#[test]
fn baseline_window_validation() {
    let w = BaselineWindow::with_default_window(0, 365).expect("valid baseline");
    assert_eq!(w.window_half_width, 15);
    assert!(w.contains_day(0));
    assert!(w.contains_day(365));
    assert!(!w.contains_day(366));

    assert!(matches!(
        BaselineWindow::new(100, 99, 15),
        Err(HeatwaveError::InvalidBaseline { .. })
    ));
    assert!(matches!(
        BaselineWindow::new(0, 100, 183),
        Err(HeatwaveError::InvalidBaseline { .. })
    ));
}

#[test]
fn gregorian_date_conversion_and_leap_years() {
    assert_eq!(date_to_days(1970, 1, 1).unwrap(), 0);
    assert_eq!(date_to_days(1969, 12, 31).unwrap(), -1);
    assert_eq!(date_to_days(1970, 1, 2).unwrap(), 1);
    assert_eq!(date_to_days(2000, 2, 29).unwrap(), 11016);
    assert_eq!(days_to_date(11016), (2000, 2, 29));
    assert_eq!(format_iso_date(11016), "2000-02-29");
    assert_eq!(
        parse_iso_date("2024-02-29").unwrap(),
        date_to_days(2024, 2, 29).unwrap()
    );

    // Calendar day 366 slots across leap vs non-leap years.
    assert_eq!(calendar_day_366(date_to_days(2023, 1, 1).unwrap()), 0);
    assert_eq!(calendar_day_366(date_to_days(2023, 2, 28).unwrap()), 58);
    assert_eq!(calendar_day_366(date_to_days(2024, 2, 29).unwrap()), 59);
    assert_eq!(calendar_day_366(date_to_days(2023, 3, 1).unwrap()), 60);
    assert_eq!(calendar_day_366(date_to_days(2023, 12, 31).unwrap()), 365);

    // Round-trip over 200+ years spanning 1900 (non-leap) and 2000 (leap).
    let start = date_to_days(1890, 1, 1).unwrap();
    let end = date_to_days(2105, 12, 31).unwrap();
    for d in start..=end {
        let (y, m, day) = days_to_date(d);
        assert_eq!(date_to_days(y, m, day).unwrap(), d);
    }

    // Invalid dates rejected (including surrounding whitespace and -0000).
    for bad in [
        "1900-02-29",
        "2023-02-29",
        "2024-04-31",
        "2024-13-01",
        "2024-00-10",
        "2024-1-01",
        "2024-01-01x",
        "abcd-01-01",
        " 2024-01-01",
        "2024-01-01 ",
        "-0000-01-01",
    ] {
        assert!(
            matches!(parse_iso_date(bad), Err(HeatwaveError::InvalidDate { .. })),
            "expected invalid date for {bad}"
        );
    }

    // Negative years round-trip cleanly.
    let neg_day = date_to_days(-1, 6, 15).unwrap();
    assert_eq!(format_iso_date(neg_day), "-0001-06-15");
    assert_eq!(parse_iso_date("-0001-06-15").unwrap(), neg_day);

    // Out-of-range year 10000 is rejected before CSV write.
    let y9999_end = date_to_days(9999, 12, 31).unwrap();
    let y10000_series = DailySeries::new(vec![y9999_end + 1], vec![30.0], vec![20.0]).unwrap();
    let mut buf = Vec::new();
    assert!(matches!(
        write_daily_csv(&mut buf, &y10000_series),
        Err(HeatwaveError::InvalidDate { .. })
    ));
}

#[test]
fn csv_supports_signed_years_and_multiline_quoted_fields() {
    let raw = "date,t_max,t_min,notes\n\
               -0001-06-15,31.5,18.0,\"station A\nline 2 with \"\"quote\"\"\"\n\
               2024-07-01,35.0,21.0,\"single line\"\n";
    let series = read_daily_csv(Cursor::new(raw)).expect("parse multiline CSV");
    assert_eq!(series.len(), 2);
    assert_eq!(format_iso_date(series.dates[0]), "-0001-06-15");
    assert_eq!(format_iso_date(series.dates[1]), "2024-07-01");

    let mut out = Vec::new();
    write_daily_csv(&mut out, &series).expect("write signed year CSV");
    let reparsed = read_daily_csv(Cursor::new(out)).expect("reparse signed year CSV");
    assert_eq!(reparsed.dates, series.dates);
}

#[test]
fn csv_round_trip_and_nan_handling() {
    let raw = "\u{feff}t_min,date,t_max,station\r\n\
               20.5,\"2024-07-01\",35.2,A\r\n\
               NA,2024-07-02,36.0,A\r\n\
               19.0,2024-07-03,,A\r\n\
               null,2024-07-04,NaN,A\r\n\
               \r\n";

    let series = read_daily_csv(Cursor::new(raw)).expect("parse CSV");
    assert_eq!(series.len(), 4);
    assert_eq!(format_iso_date(series.dates[0]), "2024-07-01");
    assert!((series.t_max[0] - 35.2).abs() < 1e-12);
    assert!(series.t_min[1].is_nan());
    assert!(series.t_max[2].is_nan());
    assert!(series.t_max[3].is_nan() && series.t_min[3].is_nan());

    let mut out = Vec::new();
    write_daily_csv(&mut out, &series).expect("write CSV");
    let reparsed = read_daily_csv(Cursor::new(out)).expect("reparse CSV");
    assert_eq!(reparsed.dates, series.dates);
    for i in 0..series.len() {
        assert_eq!(reparsed.t_max[i].is_nan(), series.t_max[i].is_nan());
        assert_eq!(reparsed.t_min[i].is_nan(), series.t_min[i].is_nan());
        if series.t_max[i].is_finite() {
            assert!((reparsed.t_max[i] - series.t_max[i]).abs() < 1e-12);
        }
        if series.t_min[i].is_finite() {
            assert!((reparsed.t_min[i] - series.t_min[i]).abs() < 1e-12);
        }
    }
}

#[test]
fn csv_rejects_malformed_inputs() {
    let cases = [
        ("", "empty CSV"),
        ("date,t_max\n2024-01-01,30.0\n", "missing t_min"),
        ("date,t_max,t_min,date\n", "duplicate date"),
        ("date,t_max,t_min\n2024-01-01,30.0\n", "short row"),
        (
            "date,t_max,t_min\n\"2024-01-01,30.0,20.0\n",
            "unclosed quote",
        ),
        (
            "date,t_max,t_min\n2024-02-30,30.0,20.0\n",
            "bad calendar date",
        ),
        ("date,t_max,t_min\n2024-01-01,inf,20.0\n", "infinity"),
        ("date,t_max,t_min\n2024-01-01,abc,20.0\n", "non-numeric"),
    ];

    for (input, label) in cases {
        let res = read_daily_csv(Cursor::new(input));
        assert!(
            matches!(res, Err(HeatwaveError::CsvParseError { .. })),
            "expected CsvParseError for {label}, got {res:?}"
        );
    }

    // Domain invariant errors still surface cleanly from CSV parsing.
    let inv = "date,t_max,t_min\n2024-01-01,15.0,20.0\n";
    assert!(matches!(
        read_daily_csv(Cursor::new(inv)),
        Err(HeatwaveError::InvertedTemperature { .. })
    ));

    let non_mono = "date,t_max,t_min\n2024-01-02,30.0,20.0\n2024-01-01,31.0,21.0\n";
    assert!(matches!(
        read_daily_csv(Cursor::new(non_mono)),
        Err(HeatwaveError::NonMonotonicDates { .. })
    ));
}
