use crate::stats::quantile_type7;
use crate::{BaselineWindow, DailySeries, HeatwaveError};

/// Minimum number of daily observations required for EHF (`30` warmup days + `3` event days).
pub const MIN_EHF_DAYS: usize = 33;

/// Safety cap on contiguous calendar expansion for gapped input series (~13,600 years).
const MAX_CALENDAR_SPAN: i64 = 5_000_000;

/// Daily Excess Heat Factor outputs aligned 1-to-1 with the input [`DailySeries`].
#[derive(Debug, Clone, PartialEq)]
pub struct EhfSeries {
    pub t_95: f64,
    pub dmi_3: Vec<f64>,
    pub dmi_30: Vec<f64>,
    pub ehi_sig: Vec<f64>,
    pub ehi_accl: Vec<f64>,
    pub ehf: Vec<f64>,
}

/// Neumaier-compensated prefix sum with explicit `NaN` count tracking.
struct MaskedPrefixSum {
    sum: Vec<f64>,
    comp: Vec<f64>,
    nan_count: Vec<usize>,
}

impl MaskedPrefixSum {
    fn new(values: &[f64]) -> Self {
        let n = values.len();
        let mut sum = Vec::with_capacity(n + 1);
        let mut comp = Vec::with_capacity(n + 1);
        let mut nan_count = Vec::with_capacity(n + 1);
        sum.push(0.0);
        comp.push(0.0);
        nan_count.push(0);

        for (i, &x) in values.iter().enumerate() {
            if x.is_finite() {
                let s_prev = sum[i];
                let t = s_prev + x;
                let delta = if s_prev.abs() >= x.abs() {
                    (s_prev - t) + x
                } else {
                    (x - t) + s_prev
                };
                sum.push(t);
                comp.push(comp[i] + delta);
                nan_count.push(nan_count[i]);
            } else {
                sum.push(sum[i]);
                comp.push(comp[i]);
                nan_count.push(nan_count[i] + 1);
            }
        }

        Self {
            sum,
            comp,
            nan_count,
        }
    }

    fn window_mean(&self, start: usize, end: usize) -> f64 {
        if start >= end || self.nan_count[end] != self.nan_count[start] {
            return f64::NAN;
        }
        let total = (self.sum[end] - self.sum[start]) + (self.comp[end] - self.comp[start]);
        total / (end - start) as f64
    }
}

fn is_contiguous_daily(dates: &[i32]) -> bool {
    dates
        .windows(2)
        .all(|w| i64::from(w[1]) - i64::from(w[0]) == 1)
}

fn compute_ehf_on_grid(daily_mean: &[f64], t_95: f64) -> EhfSeries {
    let n = daily_mean.len();
    let prefix = MaskedPrefixSum::new(daily_mean);

    let mut dmi_3 = vec![f64::NAN; n];
    let mut dmi_30 = vec![f64::NAN; n];
    let mut ehi_sig = vec![f64::NAN; n];
    let mut ehi_accl = vec![f64::NAN; n];
    let mut ehf = vec![f64::NAN; n];

    for (i, slot) in dmi_3.iter_mut().enumerate().skip(2) {
        *slot = prefix.window_mean(i - 2, i + 1);
    }

    for i in 30..n {
        let m3 = dmi_3[i];
        let m30 = prefix.window_mean(i - 30, i);
        dmi_30[i] = m30;
        if m3.is_finite() && m30.is_finite() {
            let sig = m3 - t_95;
            let accl = m3 - m30;
            let accl_factor = if accl > 1.0 { accl } else { 1.0 };
            ehi_sig[i] = sig;
            ehi_accl[i] = accl;
            ehf[i] = sig * accl_factor;
        }
    }

    EhfSeries {
        t_95,
        dmi_3,
        dmi_30,
        ehi_sig,
        ehi_accl,
        ehf,
    }
}

/// Compute Nairn & Fawcett (2013/2015) Excess Heat Factor (`DMI_3`, `DMI_30`, `EHI_sig`,
/// `EHI_accl`, and `EHF`) for a daily temperature series against `baseline`.
///
/// Missing (`NaN`) days and calendar gaps are explicitly masked so they never poison
/// subsequent rolling windows and always break active streaks.
pub fn compute_ehf_series(
    series: &DailySeries,
    baseline: BaselineWindow,
) -> Result<EhfSeries, HeatwaveError> {
    series.validate()?;
    baseline.validate()?;
    if series.len() < MIN_EHF_DAYS {
        return Err(HeatwaveError::InsufficientData {
            required: MIN_EHF_DAYS,
            actual: series.len(),
        });
    }

    let daily_mean = series.daily_mean()?;
    let baseline_means: Vec<f64> = series
        .dates
        .iter()
        .zip(daily_mean.iter())
        .filter_map(|(&d, &t)| {
            if baseline.contains_day(d) && t.is_finite() {
                Some(t)
            } else {
                None
            }
        })
        .collect();
    let t_95 = quantile_type7(&baseline_means, 0.95)?;

    if is_contiguous_daily(&series.dates) {
        return Ok(compute_ehf_on_grid(&daily_mean, t_95));
    }

    let first_day = i64::from(series.dates[0]);
    let last_day = i64::from(*series.dates.last().unwrap_or(&series.dates[0]));
    let span = last_day - first_day + 1;
    if span <= 0 || span > MAX_CALENDAR_SPAN {
        return Err(HeatwaveError::InvalidParameter {
            name: "dates",
            detail: format!("calendar span {span} exceeds maximum supported {MAX_CALENDAR_SPAN}"),
        });
    }

    let mut grid = vec![f64::NAN; span as usize];
    for (&day, &mean) in series.dates.iter().zip(daily_mean.iter()) {
        let offset = (i64::from(day) - first_day) as usize;
        grid[offset] = mean;
    }

    let full = compute_ehf_on_grid(&grid, t_95);
    let n = series.len();
    let mut dmi_3 = Vec::with_capacity(n);
    let mut dmi_30 = Vec::with_capacity(n);
    let mut ehi_sig = Vec::with_capacity(n);
    let mut ehi_accl = Vec::with_capacity(n);
    let mut ehf = Vec::with_capacity(n);

    for &day in &series.dates {
        let offset = (i64::from(day) - first_day) as usize;
        dmi_3.push(full.dmi_3[offset]);
        dmi_30.push(full.dmi_30[offset]);
        ehi_sig.push(full.ehi_sig[offset]);
        ehi_accl.push(full.ehi_accl[offset]);
        ehf.push(full.ehf[offset]);
    }

    Ok(EhfSeries {
        t_95,
        dmi_3,
        dmi_30,
        ehi_sig,
        ehi_accl,
        ehf,
    })
}
