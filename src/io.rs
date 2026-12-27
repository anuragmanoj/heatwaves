use crate::HeatwaveError;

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
