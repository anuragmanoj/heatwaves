use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use heatwaves::io::{date_to_days, days_to_date, write_daily_csv_path};
use heatwaves::DailySeries;

fn build_synthetic_series() -> DailySeries {
    let start = date_to_days(2010, 1, 1).unwrap();
    let end = date_to_days(2016, 12, 31).unwrap();
    let mut dates = Vec::new();
    let mut t_max = Vec::new();
    let mut t_min = Vec::new();

    for (idx, d) in (start..=end).enumerate() {
        let (year, month, day) = days_to_date(d);
        let year_idx = (year - 2010) as f64;
        let seasonal = 24.0 - 9.0 * ((f64::from(month) - 7.0) * 0.52).cos();
        let noise = ((idx as f64 * 1.37).sin()) * 2.5 + ((idx as f64 * 0.41).cos()) * 1.2;
        let spike = if month == 7 && (12..=17).contains(&day) && year >= 2014 {
            8.0 + 0.5 * year_idx
        } else {
            0.0
        };
        let hi = seasonal + 0.4 * year_idx + noise + spike;
        let lo = hi - 9.0;
        dates.push(d);
        t_max.push(hi);
        t_min.push(lo);
    }

    DailySeries::new(dates, t_max, t_min).unwrap()
}

#[test]
fn cli_analyze_writes_valid_json_and_handles_errors() {
    let bin = env!("CARGO_BIN_EXE_heatwaves");
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("heatwaves-cli-test-{unique}"));
    fs::create_dir_all(&tmp_dir).unwrap();

    let csv_path = tmp_dir.join("daily.csv");
    let json_path = tmp_dir.join("report.json");
    let series = build_synthetic_series();
    write_daily_csv_path(&csv_path, &series).unwrap();

    let out = Command::new(bin)
        .args([
            "analyze",
            "--input",
            csv_path.to_str().unwrap(),
            "--out",
            json_path.to_str().unwrap(),
            "--baseline-start",
            "2010-01-01",
            "--baseline-end",
            "2014-12-31",
            "--gpd-quantile",
            "0.95",
        ])
        .output()
        .expect("run heatwaves CLI");
    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json_text = fs::read_to_string(&json_path).expect("read JSON report");
    assert!(json_text.contains("\"rows\": 2557"));
    assert!(json_text.contains("\"start_date\": \"2010-01-01\""));
    assert!(json_text.contains("\"end_date\": \"2014-12-31\""));
    assert!(json_text.contains("\"t_95\":"));
    assert!(json_text.contains("\"peak_hwmi\":"));
    assert!(json_text.contains("\"n_exceedances\":"));
    assert!(json_text.contains("\"sen_slope\":"));
    assert!(!json_text.contains("NaN"));
    assert!(!json_text.contains("inf"));

    // Invalid subcommand fails cleanly with exit code 2.
    let bad = Command::new(bin)
        .arg("unknown")
        .output()
        .expect("run invalid subcommand");
    assert_eq!(bad.status.code(), Some(2));

    let _ = fs::remove_dir_all(&tmp_dir);
}
