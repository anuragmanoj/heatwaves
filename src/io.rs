use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::{DailySeries, HeatwaveError};

const MIN_YEAR: i32 = -9999;
const MAX_YEAR: i32 = 9999;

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

/// Parse a strict ISO-8601 `YYYY-MM-DD` date string (year `0000..=9999`) to day index.
pub fn parse_iso_date(raw: &str) -> Result<i32, HeatwaveError> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return Err(HeatwaveError::InvalidDate {
            raw: raw.to_string(),
        });
    }
    if !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        return Err(HeatwaveError::InvalidDate {
            raw: raw.to_string(),
        });
    }

    let year = s[0..4]
        .parse::<i32>()
        .map_err(|_| HeatwaveError::InvalidDate {
            raw: raw.to_string(),
        })?;
    let month = s[5..7]
        .parse::<u8>()
        .map_err(|_| HeatwaveError::InvalidDate {
            raw: raw.to_string(),
        })?;
    let day = s[8..10]
        .parse::<u8>()
        .map_err(|_| HeatwaveError::InvalidDate {
            raw: raw.to_string(),
        })?;

    date_to_days(year, month, day).map_err(|_| HeatwaveError::InvalidDate {
        raw: raw.to_string(),
    })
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

/// Parse a single CSV line (without trailing line terminator) into fields.
fn parse_csv_line(line: &str, line_num: usize) -> Result<Vec<String>, HeatwaveError> {
    let mut fields = Vec::new();
    let mut chars = line.chars().peekable();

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
            detail: format!("invalid numeric value '{trimmed}' in column '{col}'"),
        })?;
    if !val.is_finite() {
        return Err(HeatwaveError::CsvParseError {
            line: line_num,
            detail: format!("non-finite value '{trimmed}' in column '{col}'"),
        });
    }
    Ok(val)
}

/// Stream-parse a CSV with `date`, `t_max`, and `t_min` headers into a validated [`DailySeries`].
pub fn read_daily_csv<R: BufRead>(mut reader: R) -> Result<DailySeries, HeatwaveError> {
    let mut line_buf = String::new();
    let mut line_num = 0usize;

    // Locate first non-empty line as header.
    let header_line = loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            return Err(HeatwaveError::CsvParseError {
                line: 1,
                detail: "empty CSV input".to_string(),
            });
        }
        line_num += 1;
        let trimmed = line_buf
            .trim_end_matches(['\r', '\n'])
            .trim_start_matches('\u{feff}');
        if !trimmed.trim().is_empty() {
            break trimmed.to_string();
        }
    };

    let headers = parse_csv_line(&header_line, line_num)?;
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
                    line: line_num,
                    detail: format!("duplicate '{name}' column"),
                });
            }
        }
    }

    let (date_idx, tmax_idx, tmin_idx) = match (date_col, tmax_col, tmin_col) {
        (Some(d), Some(hi), Some(lo)) => (d, hi, lo),
        _ => {
            return Err(HeatwaveError::CsvParseError {
                line: line_num,
                detail: "header must contain 'date', 't_max', and 't_min' columns".to_string(),
            });
        }
    };

    let mut dates = Vec::new();
    let mut t_max = Vec::new();
    let mut t_min = Vec::new();

    loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_num += 1;
        let trimmed = line_buf.trim_end_matches(['\r', '\n']);
        if trimmed.trim().is_empty() {
            continue;
        }

        let fields = parse_csv_line(trimmed, line_num)?;
        if fields.len() != expected_cols {
            return Err(HeatwaveError::CsvParseError {
                line: line_num,
                detail: format!("expected {expected_cols} columns, found {}", fields.len()),
            });
        }

        let day = parse_iso_date(&fields[date_idx]).map_err(|_| HeatwaveError::CsvParseError {
            line: line_num,
            detail: format!("invalid ISO date '{}'", fields[date_idx].trim()),
        })?;
        let hi = parse_temp_field(&fields[tmax_idx], line_num, "t_max")?;
        let lo = parse_temp_field(&fields[tmin_idx], line_num, "t_min")?;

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
