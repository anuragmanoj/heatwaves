use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::{BaselineWindow, DailySeries, GpdFit, HeatwaveError, HeatwaveEvent, TrendResult};

const MIN_YEAR: i32 = -9999;
const MAX_YEAR: i32 = 9999;

/// Maximum UTF-8 bytes copied verbatim into diagnostic error previews.
const MAX_ERROR_PREVIEW_BYTES: usize = 64;

/// Maximum byte length allowed for a single logical CSV record (1 MiB).
const MAX_CSV_RECORD_BYTES: usize = 1_048_576;

fn bounded_preview(raw: &str) -> String {
    if raw.len() <= MAX_ERROR_PREVIEW_BYTES {
        return raw.to_string();
    }
    let mut end = MAX_ERROR_PREVIEW_BYTES;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}... ({} bytes)", &raw[..end], raw.len())
}

fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    max_bytes: usize,
    line_num: usize,
) -> Result<usize, HeatwaveError> {
    let mut raw = std::mem::take(buf).into_bytes();
    raw.clear();
    let limit = (max_bytes as u64).saturating_add(1);
    let bytes = reader.by_ref().take(limit).read_until(b'\n', &mut raw)?;
    if bytes > max_bytes {
        return Err(HeatwaveError::CsvParseError {
            line: line_num,
            detail: format!("CSV record exceeds maximum size of {max_bytes} bytes"),
        });
    }
    *buf = String::from_utf8(raw).map_err(|_| HeatwaveError::CsvParseError {
        line: line_num,
        detail: "invalid UTF-8 sequence in CSV record".to_string(),
    })?;
    Ok(bytes)
}

/// Cumulative days before each month in a 366-day leap calendar (`0..=335`).
const MONTH_OFFSET_LEAP: [usize; 12] = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335];

/// Returns `true` if `year` is a leap year in the proleptic Gregorian calendar.
pub fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Number of days in `month` (`1..=12`) for `year`, or `0` if `month` is out of range.
pub fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Convert a proleptic Gregorian `(year, month, day)` to signed days since `1970-01-01`.
pub fn date_to_days(year: i32, month: u8, day: u8) -> Result<i32, HeatwaveError> {
    if !(MIN_YEAR..=MAX_YEAR).contains(&year) {
        return Err(HeatwaveError::InvalidDate {
            raw: format!("{year:04}-{month:02}-{day:02}"),
        });
    }
    let dim = days_in_month(year, month);
    if dim == 0 || day == 0 || day > dim {
        return Err(HeatwaveError::InvalidDate {
            raw: format!("{year:04}-{month:02}-{day:02}"),
        });
    }

    let y = i64::from(year) - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;

    i32::try_from(days).map_err(|_| HeatwaveError::InvalidDate {
        raw: format!("{year:04}-{month:02}-{day:02}"),
    })
}

/// Convert signed days since `1970-01-01` back into proleptic Gregorian `(year, month, day)`.
pub fn days_to_date(days: i32) -> (i32, u8, u8) {
    let z = i64::from(days) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = (y + i64::from(m <= 2)) as i32;
    (year, m as u8, d as u8)
}

/// Map a day index to a 366-slot canonical calendar day (`0..=365`), where
/// Jan 1 = 0, Feb 28 = 58, Feb 29 = 59, Mar 1 = 60, and Dec 31 = 365.
pub fn calendar_day_366(days: i32) -> usize {
    let (_, month, day) = days_to_date(days);
    MONTH_OFFSET_LEAP[usize::from(month - 1)] + usize::from(day - 1)
}

/// Parse a strict ISO-8601 `YYYY-MM-DD` (or `-YYYY-MM-DD` for years `-9999..=-1`) date string.
pub fn parse_iso_date(raw: &str) -> Result<i32, HeatwaveError> {
    let invalid = || HeatwaveError::InvalidDate {
        raw: bounded_preview(raw),
    };
    let (neg, body) = match raw.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, raw),
    };
    let bytes = body.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return Err(invalid());
    }
    if !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        return Err(invalid());
    }

    let abs_year = body[0..4].parse::<i32>().map_err(|_| invalid())?;
    if neg && abs_year == 0 {
        return Err(invalid());
    }
    let year = if neg { -abs_year } else { abs_year };
    let month = body[5..7].parse::<u8>().map_err(|_| invalid())?;
    let day = body[8..10].parse::<u8>().map_err(|_| invalid())?;

    date_to_days(year, month, day).map_err(|_| invalid())
}

/// Format a proleptic Gregorian day index as `YYYY-MM-DD` (with leading `-` for negative years).
pub fn format_iso_date(days: i32) -> String {
    let (year, month, day) = days_to_date(days);
    if year < 0 {
        format!("-{:04}-{month:02}-{day:02}", year.unsigned_abs())
    } else {
        format!("{year:04}-{month:02}-{day:02}")
    }
}

/// Parse a complete RFC-4180 CSV record (which may span multiple lines inside quoted fields).
fn parse_csv_record(record: &str, line_num: usize) -> Result<Vec<String>, HeatwaveError> {
    let mut fields = Vec::new();
    let mut chars = record.chars().peekable();

    loop {
        let mut field = String::new();
        if chars.peek() == Some(&'"') {
            chars.next();
            let mut closed = false;
            while let Some(ch) = chars.next() {
                if ch == '"' {
                    if chars.peek() == Some(&'"') {
                        chars.next();
                        field.push('"');
                    } else {
                        closed = true;
                        break;
                    }
                } else {
                    field.push(ch);
                }
            }
            if !closed {
                return Err(HeatwaveError::CsvParseError {
                    line: line_num,
                    detail: "unclosed quoted field".to_string(),
                });
            }
            match chars.next() {
                Some(',') => {
                    fields.push(field);
                    continue;
                }
                None => {
                    fields.push(field);
                    break;
                }
                Some(extra) => {
                    return Err(HeatwaveError::CsvParseError {
                        line: line_num,
                        detail: format!("unexpected character '{extra}' after closing quote"),
                    });
                }
            }
        } else {
            let mut saw_comma = false;
            for ch in chars.by_ref() {
                if ch == ',' {
                    saw_comma = true;
                    break;
                }
                if ch == '"' {
                    return Err(HeatwaveError::CsvParseError {
                        line: line_num,
                        detail: "unexpected quote inside unquoted field".to_string(),
                    });
                }
                field.push(ch);
            }
            fields.push(field);
            if !saw_comma {
                break;
            }
        }
    }

    Ok(fields)
}

fn update_quote_state(chunk: &str, in_quotes: &mut bool, at_field_start: &mut bool) {
    let mut chars = chunk.chars().peekable();
    while let Some(ch) = chars.next() {
        if *in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                } else {
                    *in_quotes = false;
                }
            }
        } else if ch == '"' && *at_field_start {
            *in_quotes = true;
            *at_field_start = false;
        } else {
            *at_field_start = ch == ',';
        }
    }
}

fn finish_quoted_record<R: BufRead>(
    reader: &mut R,
    mut record: String,
    line_buf: &mut String,
    line_num: &mut usize,
    start_line: usize,
) -> Result<String, HeatwaveError> {
    let mut in_quotes = false;
    let mut at_field_start = true;
    update_quote_state(&record, &mut in_quotes, &mut at_field_start);

    while in_quotes {
        let remaining = MAX_CSV_RECORD_BYTES.saturating_sub(record.len());
        if remaining == 0 {
            return Err(HeatwaveError::CsvParseError {
                line: start_line,
                detail: format!("CSV record exceeds maximum size of {MAX_CSV_RECORD_BYTES} bytes"),
            });
        }
        let more = read_line_bounded(reader, line_buf, remaining, *line_num + 1)?;
        if more == 0 {
            return Err(HeatwaveError::CsvParseError {
                line: start_line,
                detail: "unclosed quoted field".to_string(),
            });
        }
        *line_num += 1;
        let cont = line_buf.trim_end_matches(['\r', '\n']);
        if record.len().saturating_add(1).saturating_add(cont.len()) > MAX_CSV_RECORD_BYTES {
            return Err(HeatwaveError::CsvParseError {
                line: start_line,
                detail: format!("CSV record exceeds maximum size of {MAX_CSV_RECORD_BYTES} bytes"),
            });
        }
        record.push('\n');
        record.push_str(cont);
        update_quote_state(cont, &mut in_quotes, &mut at_field_start);
    }

    Ok(record)
}

/// Read the next non-empty logical CSV record, joining continuation lines inside quoted fields.
fn read_next_record<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_num: &mut usize,
    strip_bom: bool,
) -> Result<Option<(usize, String)>, HeatwaveError> {
    loop {
        let bytes = read_line_bounded(reader, line_buf, MAX_CSV_RECORD_BYTES, *line_num + 1)?;
        if bytes == 0 {
            return Ok(None);
        }
        *line_num += 1;
        let start_line = *line_num;
        let mut first = line_buf.trim_end_matches(['\r', '\n']);
        if strip_bom {
            first = first.trim_start_matches('\u{feff}');
        }
        if first.trim().is_empty() {
            continue;
        }

        let first_owned = first.to_string();
        let record = finish_quoted_record(reader, first_owned, line_buf, line_num, start_line)?;
        return Ok(Some((start_line, record)));
    }
}

fn parse_temp_field(raw: &str, line_num: usize, col: &str) -> Result<f64, HeatwaveError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("nan")
        || trimmed.eq_ignore_ascii_case("null")
    {
        return Ok(f64::NAN);
    }

    let val = trimmed
        .parse::<f64>()
        .map_err(|_| HeatwaveError::CsvParseError {
            line: line_num,
            detail: format!(
                "invalid numeric value '{}' in column '{col}'",
                bounded_preview(trimmed)
            ),
        })?;
    if !val.is_finite() {
        return Err(HeatwaveError::CsvParseError {
            line: line_num,
            detail: format!(
                "non-finite value '{}' in column '{col}'",
                bounded_preview(trimmed)
            ),
        });
    }
    Ok(val)
}

/// Stream-parse a CSV with `date`, `t_max`, and `t_min` headers into a validated [`DailySeries`].
pub fn read_daily_csv<R: BufRead>(mut reader: R) -> Result<DailySeries, HeatwaveError> {
    let mut line_buf = String::new();
    let mut line_num = 0usize;

    let (header_line_num, header_record) =
        match read_next_record(&mut reader, &mut line_buf, &mut line_num, true)? {
            Some(rec) => rec,
            None => {
                return Err(HeatwaveError::CsvParseError {
                    line: 1,
                    detail: "empty CSV input".to_string(),
                });
            }
        };

    let headers = parse_csv_record(&header_record, header_line_num)?;
    let expected_cols = headers.len();
    let mut date_col = None;
    let mut tmax_col = None;
    let mut tmin_col = None;

    for (idx, h) in headers.iter().enumerate() {
        let key = h.trim().to_ascii_lowercase();
        let target = match key.as_str() {
            "date" => Some((&mut date_col, "date")),
            "t_max" => Some((&mut tmax_col, "t_max")),
            "t_min" => Some((&mut tmin_col, "t_min")),
            _ => None,
        };
        if let Some((slot, name)) = target {
            if slot.replace(idx).is_some() {
                return Err(HeatwaveError::CsvParseError {
                    line: header_line_num,
                    detail: format!("duplicate '{name}' column"),
                });
            }
        }
    }

    let (date_idx, tmax_idx, tmin_idx) = match (date_col, tmax_col, tmin_col) {
        (Some(d), Some(hi), Some(lo)) => (d, hi, lo),
        _ => {
            return Err(HeatwaveError::CsvParseError {
                line: header_line_num,
                detail: "header must contain 'date', 't_max', and 't_min' columns".to_string(),
            });
        }
    };

    let mut dates = Vec::new();
    let mut t_max = Vec::new();
    let mut t_min = Vec::new();

    loop {
        let bytes = read_line_bounded(
            &mut reader,
            &mut line_buf,
            MAX_CSV_RECORD_BYTES,
            line_num + 1,
        )?;
        if bytes == 0 {
            break;
        }
        line_num += 1;
        let rec_line = line_num;
        let trimmed = line_buf.trim_end_matches(['\r', '\n']);
        if trimmed.trim().is_empty() {
            continue;
        }

        let (day, hi, lo) = if !trimmed.contains('"') {
            let mut col_count = 0usize;
            let mut date_field = "";
            let mut tmax_field = "";
            let mut tmin_field = "";
            for field in trimmed.split(',') {
                if col_count == date_idx {
                    date_field = field;
                }
                if col_count == tmax_idx {
                    tmax_field = field;
                }
                if col_count == tmin_idx {
                    tmin_field = field;
                }
                col_count += 1;
            }
            if col_count != expected_cols {
                return Err(HeatwaveError::CsvParseError {
                    line: rec_line,
                    detail: format!("expected {expected_cols} columns, found {col_count}"),
                });
            }
            let day =
                parse_iso_date(date_field.trim()).map_err(|_| HeatwaveError::CsvParseError {
                    line: rec_line,
                    detail: format!("invalid ISO date '{}'", bounded_preview(date_field.trim())),
                })?;
            let hi = parse_temp_field(tmax_field, rec_line, "t_max")?;
            let lo = parse_temp_field(tmin_field, rec_line, "t_min")?;
            (day, hi, lo)
        } else {
            let first_owned = trimmed.to_string();
            let record = finish_quoted_record(
                &mut reader,
                first_owned,
                &mut line_buf,
                &mut line_num,
                rec_line,
            )?;
            let fields = parse_csv_record(&record, rec_line)?;
            if fields.len() != expected_cols {
                return Err(HeatwaveError::CsvParseError {
                    line: rec_line,
                    detail: format!("expected {expected_cols} columns, found {}", fields.len()),
                });
            }
            let day = parse_iso_date(fields[date_idx].trim()).map_err(|_| {
                HeatwaveError::CsvParseError {
                    line: rec_line,
                    detail: format!(
                        "invalid ISO date '{}'",
                        bounded_preview(fields[date_idx].trim())
                    ),
                }
            })?;
            let hi = parse_temp_field(&fields[tmax_idx], rec_line, "t_max")?;
            let lo = parse_temp_field(&fields[tmin_idx], rec_line, "t_min")?;
            (day, hi, lo)
        };

        dates.push(day);
        t_max.push(hi);
        t_min.push(lo);
    }

    DailySeries::new(dates, t_max, t_min)
}

/// Convenience helper to stream-read a [`DailySeries`] from a filesystem path.
pub fn read_daily_csv_path<P: AsRef<Path>>(path: P) -> Result<DailySeries, HeatwaveError> {
    let file = File::open(path)?;
    read_daily_csv(BufReader::new(file))
}

fn format_temp(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v == 0.0 {
        "0".to_string()
    } else {
        format!("{v}")
    }
}

/// Write a validated [`DailySeries`] in canonical `date,t_max,t_min` CSV format.
pub fn write_daily_csv<W: Write>(
    writer: &mut W,
    series: &DailySeries,
) -> Result<(), HeatwaveError> {
    series.validate()?;
    for &day in &series.dates {
        let (year, _, _) = days_to_date(day);
        if !(MIN_YEAR..=MAX_YEAR).contains(&year) {
            return Err(HeatwaveError::InvalidDate {
                raw: format_iso_date(day),
            });
        }
    }
    writeln!(writer, "date,t_max,t_min")?;
    for i in 0..series.len() {
        writeln!(
            writer,
            "{},{},{}",
            format_iso_date(series.dates[i]),
            format_temp(series.t_max[i]),
            format_temp(series.t_min[i])
        )?;
    }
    Ok(())
}

/// Convenience helper to write a [`DailySeries`] to a filesystem path with buffered I/O.
pub fn write_daily_csv_path<P: AsRef<Path>>(
    path: P,
    series: &DailySeries,
) -> Result<(), HeatwaveError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_daily_csv(&mut writer, series)?;
    writer.flush()?;
    Ok(())
}

/// Complete climate analysis summary serialized to deterministic RFC-8259 JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalysisReport {
    pub rows: usize,
    pub baseline: BaselineWindow,
    pub t_95: f64,
    pub max_ehf: f64,
    pub sum_positive_ehf: f64,
    pub total_heatwave_days: usize,
    pub max_duration: usize,
    pub events: Vec<HeatwaveEvent>,
    pub event_dates: Vec<(i32, i32)>,
    pub t_25_ref: f64,
    pub t_75_ref: f64,
    pub hwmi_event_count: usize,
    pub peak_hwmi: f64,
    pub total_hwmi: f64,
    pub max_daily_magnitude: f64,
    pub gpd_quantile: f64,
    pub gpd: GpdFit,
    pub trend_years: usize,
    pub trend: Option<TrendResult>,
}

/// Append a JSON-escaped string literal (including enclosing double quotes).
pub fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Append a JSON number literal for finite `f64` (normalizing `-0.0` to `0`) or `null` otherwise.
pub fn push_json_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("null");
    } else if v == 0.0 {
        out.push('0');
    } else {
        let _ = write!(out, "{v}");
    }
}

/// Serialize an [`AnalysisReport`] into deterministic pretty-printed RFC-8259 JSON.
pub fn format_analysis_json(report: &AnalysisReport) -> Result<String, HeatwaveError> {
    if report.events.len() != report.event_dates.len() {
        return Err(HeatwaveError::LengthMismatch {
            dates: report.event_dates.len(),
            t_max: report.events.len(),
            t_min: report.events.len(),
        });
    }

    let mut out = String::with_capacity(1024 + report.events.len() * 160);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"rows\": {},", report.rows);

    out.push_str("  \"baseline\": {\n");
    out.push_str("    \"start_date\": ");
    push_json_string(&mut out, &format_iso_date(report.baseline.start_day));
    out.push_str(",\n    \"end_date\": ");
    push_json_string(&mut out, &format_iso_date(report.baseline.end_day));
    let _ = writeln!(
        out,
        ",\n    \"window_half_width\": {}",
        report.baseline.window_half_width
    );
    out.push_str("  },\n");

    out.push_str("  \"ehf\": {\n    \"t_95\": ");
    push_json_f64(&mut out, report.t_95);
    let _ = write!(
        out,
        ",\n    \"event_count\": {},\n    \"total_heatwave_days\": {},\n    \"max_duration\": {},\n    \"max_ehf\": ",
        report.events.len(),
        report.total_heatwave_days,
        report.max_duration
    );
    push_json_f64(&mut out, report.max_ehf);
    out.push_str(",\n    \"sum_positive_ehf\": ");
    push_json_f64(&mut out, report.sum_positive_ehf);
    out.push_str(",\n    \"events\": [");
    for (idx, (ev, &(sd, ed))) in report
        .events
        .iter()
        .zip(report.event_dates.iter())
        .enumerate()
    {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n      {\n        \"start_date\": ");
        push_json_string(&mut out, &format_iso_date(sd));
        out.push_str(",\n        \"end_date\": ");
        push_json_string(&mut out, &format_iso_date(ed));
        let _ = write!(
            out,
            ",\n        \"start_idx\": {},\n        \"end_idx\": {},\n        \"duration\": {},\n        \"peak_ehf\": ",
            ev.start_idx, ev.end_idx, ev.duration
        );
        push_json_f64(&mut out, ev.peak_ehf);
        out.push_str(",\n        \"cumulative_ehf\": ");
        push_json_f64(&mut out, ev.cumulative_ehf);
        out.push_str(",\n        \"hwmi\": ");
        push_json_f64(&mut out, ev.hwmi);
        out.push_str("\n      }");
    }
    if !report.events.is_empty() {
        out.push_str("\n    ");
    }
    out.push_str("]\n  },\n");

    out.push_str("  \"hwmi\": {\n    \"t_25_ref\": ");
    push_json_f64(&mut out, report.t_25_ref);
    out.push_str(",\n    \"t_75_ref\": ");
    push_json_f64(&mut out, report.t_75_ref);
    let _ = write!(
        out,
        ",\n    \"event_count\": {},\n    \"peak_hwmi\": ",
        report.hwmi_event_count
    );
    push_json_f64(&mut out, report.peak_hwmi);
    out.push_str(",\n    \"total_hwmi\": ");
    push_json_f64(&mut out, report.total_hwmi);
    out.push_str(",\n    \"max_daily_magnitude\": ");
    push_json_f64(&mut out, report.max_daily_magnitude);
    out.push_str("\n  },\n");

    out.push_str("  \"gpd\": {\n    \"quantile\": ");
    push_json_f64(&mut out, report.gpd_quantile);
    out.push_str(",\n    \"threshold\": ");
    push_json_f64(&mut out, report.gpd.threshold);
    let _ = write!(
        out,
        ",\n    \"n_exceedances\": {},\n    \"xi\": ",
        report.gpd.n_exceedances
    );
    push_json_f64(&mut out, report.gpd.xi);
    out.push_str(",\n    \"sigma\": ");
    push_json_f64(&mut out, report.gpd.sigma);
    out.push_str(",\n    \"log_likelihood\": ");
    push_json_f64(&mut out, report.gpd.log_likelihood);
    out.push_str("\n  },\n");

    out.push_str("  \"trend\": ");
    match report.trend {
        Some(tr) => {
            let _ = write!(
                out,
                "{{\n    \"series\": \"annual_max_t_max\",\n    \"n_years\": {},\n    \"tau\": ",
                report.trend_years
            );
            push_json_f64(&mut out, tr.tau);
            out.push_str(",\n    \"s_stat\": ");
            push_json_f64(&mut out, tr.s_stat);
            out.push_str(",\n    \"p_value\": ");
            push_json_f64(&mut out, tr.p_value);
            out.push_str(",\n    \"sen_slope\": ");
            push_json_f64(&mut out, tr.sen_slope);
            out.push_str(",\n    \"intercept\": ");
            push_json_f64(&mut out, tr.intercept);
            out.push_str("\n  }\n");
        }
        None => {
            out.push_str("null\n");
        }
    }
    out.push_str("}\n");

    Ok(out)
}
