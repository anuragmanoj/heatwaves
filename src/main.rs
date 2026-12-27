#![forbid(unsafe_code)]

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use heatwaves::ehf::detect_heatwaves;
use heatwaves::evt::fit_pot_gpd;
use heatwaves::io::{
    date_to_days, days_to_date, format_analysis_json, is_leap_year, parse_iso_date,
    read_daily_csv_path, AnalysisReport,
};
use heatwaves::stats::quantile_type7;
use heatwaves::trend::{annual_maxima, mann_kendall_theil_sen_xy, MIN_TREND_POINTS};
use heatwaves::{BaselineWindow, HeatwaveError, DEFAULT_WINDOW_HALF_WIDTH};

const USAGE: &str = "\
heatwaves — zero-dependency climate heatwave analysis CLI

USAGE:
    heatwaves analyze --input <csv> --out <json> [OPTIONS]

OPTIONS:
    --input <path>               Input daily CSV file (date,t_max,t_min)
    --out <path>                 Output JSON path (or '-' for stdout)
    --baseline-start <YYYY-MM-DD> Inclusive baseline start date (default: series start)
    --baseline-end <YYYY-MM-DD>   Inclusive baseline end date (default: +30y clamped to series end)
    --window-half-width <usize>   Calendar half-width for HWMI T_90(d) (default: 15 -> 31 days)
    --gpd-quantile <f64>          Threshold quantile in (0, 1) for POT GPD (default: 0.95)
    -h, --help                    Print help
    -V, --version                 Print version";

enum OutputTarget {
    Stdout,
    File(PathBuf),
}

struct AnalyzeArgs {
    input: PathBuf,
    out: OutputTarget,
    baseline_start: Option<i32>,
    baseline_end: Option<i32>,
    window_half_width: usize,
    gpd_quantile: f64,
}

fn parse_analyze_args(args: &[OsString]) -> Result<AnalyzeArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut out: Option<OutputTarget> = None;
    let mut baseline_start: Option<i32> = None;
    let mut baseline_end: Option<i32> = None;
    let mut window_half_width = DEFAULT_WINDOW_HALF_WIDTH;
    let mut gpd_quantile = 0.95_f64;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i]
            .to_str()
            .ok_or_else(|| "non-UTF-8 flag argument".to_string())?;
        let next_os = |idx: &mut usize, name: &str| -> Result<&OsStr, String> {
            *idx += 1;
            args.get(*idx)
                .map(OsString::as_os_str)
                .ok_or_else(|| format!("missing value for {name}"))
        };
        let next_str = |idx: &mut usize, name: &str| -> Result<&str, String> {
            next_os(idx, name)?
                .to_str()
                .ok_or_else(|| format!("non-UTF-8 value for {name}"))
        };

        match flag {
            "--input" => {
                if input.is_some() {
                    return Err("duplicate --input argument".to_string());
                }
                input = Some(PathBuf::from(next_os(&mut i, "--input")?));
            }
            "--out" => {
                if out.is_some() {
                    return Err("duplicate --out argument".to_string());
                }
                let raw = next_os(&mut i, "--out")?;
                out = Some(if raw == OsStr::new("-") {
                    OutputTarget::Stdout
                } else {
                    OutputTarget::File(PathBuf::from(raw))
                });
            }
            "--baseline-start" => {
                let raw = next_str(&mut i, "--baseline-start")?;
                let day = parse_iso_date(raw)
                    .map_err(|e| format!("invalid --baseline-start '{raw}': {e}"))?;
                baseline_start = Some(day);
            }
            "--baseline-end" => {
                let raw = next_str(&mut i, "--baseline-end")?;
                let day = parse_iso_date(raw)
                    .map_err(|e| format!("invalid --baseline-end '{raw}': {e}"))?;
                baseline_end = Some(day);
            }
            "--window-half-width" => {
                let raw = next_str(&mut i, "--window-half-width")?;
                window_half_width = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --window-half-width '{raw}'"))?;
            }
            "--gpd-quantile" => {
                let raw = next_str(&mut i, "--gpd-quantile")?;
                gpd_quantile = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --gpd-quantile '{raw}'"))?;
                if !gpd_quantile.is_finite() || gpd_quantile <= 0.0 || gpd_quantile >= 1.0 {
                    return Err(format!(
                        "--gpd-quantile must lie strictly in (0, 1), got {gpd_quantile}"
                    ));
                }
            }
            other => return Err(format!("unrecognized argument: {other}")),
        }
        i += 1;
    }

    let input = input.ok_or_else(|| "missing required --input <csv>".to_string())?;
    let out = out.ok_or_else(|| "missing required --out <json>".to_string())?;

    Ok(AnalyzeArgs {
        input,
        out,
        baseline_start,
        baseline_end,
        window_half_width,
        gpd_quantile,
    })
}

fn default_thirty_year_end(start_day: i32, last_day: i32) -> i32 {
    let (start_year, month, day) = days_to_date(start_day);
    let target_year = start_year.saturating_add(30);
    if target_year > 9999 {
        return last_day;
    }
    let anniv_minus_one = if month == 2 && day == 29 && !is_leap_year(target_year) {
        date_to_days(target_year, 2, 28).unwrap_or(last_day)
    } else {
        date_to_days(target_year, month, day)
            .map(|d| d - 1)
            .unwrap_or(last_day)
    };
    anniv_minus_one.min(last_day)
}

fn same_file_identity(input: &Path, output: &Path) -> bool {
    if input == output {
        return true;
    }
    if let (Ok(cin), Ok(cout)) = (fs::canonicalize(input), fs::canonicalize(output)) {
        if cin == cout {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(min), Ok(mout)) = (fs::metadata(input), fs::metadata(output)) {
            if min.dev() == mout.dev() && min.ino() == mout.ino() {
                return true;
            }
        }
    }
    false
}

fn run_analyze(cfg: AnalyzeArgs) -> Result<(), HeatwaveError> {
    if let OutputTarget::File(ref out_path) = cfg.out {
        if same_file_identity(&cfg.input, out_path) {
            return Err(HeatwaveError::InvalidParameter {
                name: "out",
                detail: "output path must not alias input CSV file".to_string(),
            });
        }
    }

    let series = read_daily_csv_path(&cfg.input)?;
    if series.is_empty() {
        return Err(HeatwaveError::InsufficientData {
            required: 33,
            actual: 0,
        });
    }

    let first_day = series.dates[0];
    let last_day = series.dates[series.len() - 1];
    let start_day = cfg.baseline_start.unwrap_or(first_day);
    let end_day = cfg
        .baseline_end
        .unwrap_or_else(|| default_thirty_year_end(start_day, last_day));
    let baseline = BaselineWindow::new(start_day, end_day, cfg.window_half_width)?;

    let (ehf_series, hwmi_series, events) = detect_heatwaves(&series, baseline)?;
    let mut max_ehf = 0.0_f64;
    let mut sum_positive_ehf = 0.0_f64;
    for &v in &ehf_series.ehf {
        if v.is_finite() && v > 0.0 {
            if v > max_ehf {
                max_ehf = v;
            }
            sum_positive_ehf += v;
        }
    }

    let total_heatwave_days: usize = events.iter().map(|e| e.duration).sum();
    let max_duration: usize = events.iter().map(|e| e.duration).max().unwrap_or(0);
    let event_dates: Vec<(i32, i32)> = events
        .iter()
        .map(|e| (series.dates[e.start_idx], series.dates[e.end_idx]))
        .collect();

    let max_daily_magnitude = hwmi_series
        .daily_magnitude
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);

    let gpd_threshold = quantile_type7(&series.t_max, cfg.gpd_quantile)?;
    let gpd = fit_pot_gpd(&series.t_max, gpd_threshold)?;

    let (years, maxima) = annual_maxima(&series)?;
    let trend = if years.len() >= MIN_TREND_POINTS {
        let years_f64: Vec<f64> = years.iter().map(|&y| f64::from(y)).collect();
        Some(mann_kendall_theil_sen_xy(&years_f64, &maxima)?)
    } else {
        None
    };

    let report = AnalysisReport {
        rows: series.len(),
        baseline,
        t_95: ehf_series.t_95,
        max_ehf,
        sum_positive_ehf,
        total_heatwave_days,
        max_duration,
        events,
        event_dates,
        t_25_ref: hwmi_series.t_25_ref,
        t_75_ref: hwmi_series.t_75_ref,
        hwmi_event_count: hwmi_series.events.len(),
        peak_hwmi: hwmi_series.peak_hwmi,
        total_hwmi: hwmi_series.total_hwmi,
        max_daily_magnitude,
        gpd_quantile: cfg.gpd_quantile,
        gpd,
        trend_years: years.len(),
        trend,
    };

    let json = format_analysis_json(&report)?;
    match cfg.out {
        OutputTarget::Stdout => {
            let mut stdout = io::stdout().lock();
            stdout.write_all(json.as_bytes())?;
            stdout.flush()?;
        }
        OutputTarget::File(out_path) => {
            let file = File::create(&out_path)?;
            let mut writer = BufWriter::new(file);
            writer.write_all(json.as_bytes())?;
            writer.flush()?;
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.is_empty() || args[0] == OsStr::new("-h") || args[0] == OsStr::new("--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args[0] == OsStr::new("-V") || args[0] == OsStr::new("--version") {
        println!("heatwaves {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    if args[0] != OsStr::new("analyze") {
        eprintln!(
            "error: unknown subcommand '{}'\n\n{USAGE}",
            args[0].to_string_lossy()
        );
        return ExitCode::from(2);
    }

    if args[1..]
        .iter()
        .any(|a| a == OsStr::new("-h") || a == OsStr::new("--help"))
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let parsed = match parse_analyze_args(&args[1..]) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };

    match run_analyze(parsed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
