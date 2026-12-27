#![forbid(unsafe_code)]

pub mod ehf;
pub mod evt;
pub mod io;
pub mod stats;
pub mod trend;

use std::fmt;

/// Default half-width for the 31-day centered calendar baseline window (`-15..=+15`).
pub const DEFAULT_WINDOW_HALF_WIDTH: usize = 15;

/// Errors returned by heatwave analysis, parsing, and statistical routines.
#[derive(Debug, Clone, PartialEq)]
pub enum HeatwaveError {
    LengthMismatch {
        dates: usize,
        t_max: usize,
        t_min: usize,
    },
    NonMonotonicDates {
        index: usize,
        prev: i32,
        curr: i32,
    },
    InvertedTemperature {
        index: usize,
        t_max: f64,
        t_min: f64,
    },
    NonFiniteValue {
        index: usize,
        field: &'static str,
    },
    InvalidDate {
        raw: String,
    },
    InvalidBaseline {
        start_day: i32,
        end_day: i32,
        window_half_width: usize,
    },
    InvalidParameter {
        name: &'static str,
        detail: String,
    },
    InsufficientData {
        required: usize,
        actual: usize,
    },
    DegenerateSpread {
        detail: String,
    },
    ConvergenceFailed {
        detail: String,
    },
    CsvParseError {
        line: usize,
        detail: String,
    },
    IoError(String),
}

impl fmt::Display for HeatwaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                dates,
                t_max,
                t_min,
            } => write!(
                f,
                "series length mismatch: dates={dates}, t_max={t_max}, t_min={t_min}"
            ),
            Self::NonMonotonicDates { index, prev, curr } => write!(
                f,
                "dates must be strictly increasing at index {index}: prev={prev}, curr={curr}"
            ),
            Self::InvertedTemperature {
                index,
                t_max,
                t_min,
            } => write!(
                f,
                "temperature inversion at index {index}: t_max={t_max} < t_min={t_min}"
            ),
            Self::NonFiniteValue { index, field } => {
                write!(f, "non-finite value in {field} at index {index}")
            }
            Self::InvalidDate { raw } => write!(f, "invalid date: {raw}"),
            Self::InvalidBaseline {
                start_day,
                end_day,
                window_half_width,
            } => write!(
                f,
                "invalid baseline window: start_day={start_day}, end_day={end_day}, window_half_width={window_half_width}"
            ),
            Self::InvalidParameter { name, detail } => {
                write!(f, "invalid parameter `{name}`: {detail}")
            }
            Self::InsufficientData { required, actual } => {
                write!(f, "insufficient data: required {required}, got {actual}")
            }
            Self::DegenerateSpread { detail } => write!(f, "degenerate spread: {detail}"),
            Self::ConvergenceFailed { detail } => write!(f, "convergence failed: {detail}"),
            Self::CsvParseError { line, detail } => {
                write!(f, "CSV parse error on line {line}: {detail}")
            }
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for HeatwaveError {}

impl From<std::io::Error> for HeatwaveError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}

/// Daily maximum and minimum temperature series indexed by proleptic Gregorian day count
/// since Unix epoch (`1970-01-01 = 0`).
#[derive(Debug, Clone, PartialEq)]
pub struct DailySeries {
    pub dates: Vec<i32>,
    pub t_max: Vec<f64>,
    pub t_min: Vec<f64>,
}

impl DailySeries {
    /// Construct and validate a daily temperature series.
    pub fn new(dates: Vec<i32>, t_max: Vec<f64>, t_min: Vec<f64>) -> Result<Self, HeatwaveError> {
        let series = Self {
            dates,
            t_max,
            t_min,
        };
        series.validate()?;
        Ok(series)
    }

    /// Validate all structural and physical invariants on the series.
    pub fn validate(&self) -> Result<(), HeatwaveError> {
        let n = self.dates.len();
        if self.t_max.len() != n || self.t_min.len() != n {
            return Err(HeatwaveError::LengthMismatch {
                dates: n,
                t_max: self.t_max.len(),
                t_min: self.t_min.len(),
            });
        }

        for i in 0..n {
            if i > 0 && self.dates[i] <= self.dates[i - 1] {
                return Err(HeatwaveError::NonMonotonicDates {
                    index: i,
                    prev: self.dates[i - 1],
                    curr: self.dates[i],
                });
            }

            let tmax = self.t_max[i];
            let tmin = self.t_min[i];
            if tmax.is_infinite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: i,
                    field: "t_max",
                });
            }
            if tmin.is_infinite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: i,
                    field: "t_min",
                });
            }
            if tmax.is_finite() && tmin.is_finite() && tmax < tmin {
                return Err(HeatwaveError::InvertedTemperature {
                    index: i,
                    t_max: tmax,
                    t_min: tmin,
                });
            }
        }

        Ok(())
    }

    /// Number of daily observations.
    pub fn len(&self) -> usize {
        self.dates.len()
    }

    /// True if the series contains zero observations.
    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }

    /// Compute daily mean temperature `(t_max + t_min) / 2.0`, preserving `NaN` when
    /// either endpoint is missing.
    pub fn daily_mean(&self) -> Result<Vec<f64>, HeatwaveError> {
        self.validate()?;
        let mut means = Vec::with_capacity(self.dates.len());
        for (&tmax, &tmin) in self.t_max.iter().zip(self.t_min.iter()) {
            if tmax.is_finite() && tmin.is_finite() {
                means.push(0.5 * (tmax + tmin));
            } else {
                means.push(f64::NAN);
            }
        }
        Ok(means)
    }
}

/// Inclusive reference baseline window in proleptic Gregorian days and calendar window half-width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaselineWindow {
    pub start_day: i32,
    pub end_day: i32,
    pub window_half_width: usize,
}

impl BaselineWindow {
    /// Construct and validate a baseline window.
    pub fn new(
        start_day: i32,
        end_day: i32,
        window_half_width: usize,
    ) -> Result<Self, HeatwaveError> {
        let window = Self {
            start_day,
            end_day,
            window_half_width,
        };
        window.validate()?;
        Ok(window)
    }

    /// Construct a baseline window with the default 31-day centered window (`half_width = 15`).
    pub fn with_default_window(start_day: i32, end_day: i32) -> Result<Self, HeatwaveError> {
        Self::new(start_day, end_day, DEFAULT_WINDOW_HALF_WIDTH)
    }

    /// Validate that `start_day <= end_day` and `window_half_width <= 182`.
    pub fn validate(&self) -> Result<(), HeatwaveError> {
        if self.start_day > self.end_day || self.window_half_width > 182 {
            return Err(HeatwaveError::InvalidBaseline {
                start_day: self.start_day,
                end_day: self.end_day,
                window_half_width: self.window_half_width,
            });
        }
        Ok(())
    }

    /// True if `day` lies inside the inclusive baseline period.
    pub fn contains_day(&self, day: i32) -> bool {
        day >= self.start_day && day <= self.end_day
    }
}

/// Detected heatwave event over inclusive index bounds `[start_idx, end_idx]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatwaveEvent {
    pub start_idx: usize,
    pub end_idx: usize,
    pub duration: usize,
    pub peak_ehf: f64,
    pub cumulative_ehf: f64,
    pub hwmi: f64,
}

/// Generalized Pareto Distribution Maximum Likelihood Estimate over threshold exceedances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpdFit {
    pub xi: f64,
    pub sigma: f64,
    pub threshold: f64,
    pub n_exceedances: usize,
    pub log_likelihood: f64,
}

/// Tie-corrected Mann-Kendall and Theil-Sen trend test summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrendResult {
    pub tau: f64,
    pub s_stat: f64,
    pub p_value: f64,
    pub sen_slope: f64,
    pub intercept: f64,
}
