use std::collections::BTreeMap;

use crate::io::{calendar_day_366, days_to_date};
use crate::stats::{calendar_window_quantiles, quantile_type7, quantile_type7_sorted};
use crate::{BaselineWindow, DailySeries, HeatwaveError, HeatwaveEvent};

/// Minimum number of daily observations required for EHF (`30` warmup days + `3` event days).
pub const MIN_EHF_DAYS: usize = 33;

/// Minimum consecutive positive-EHF calendar days constituting a heatwave event.
pub const MIN_HEATWAVE_DURATION: usize = 3;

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
    fn new(values: &[f64]) -> Result<Self, HeatwaveError> {
        let n = values.len();
        let mut sum = Vec::with_capacity(n + 1);
        let mut comp = Vec::with_capacity(n + 1);
        let mut nan_count = Vec::with_capacity(n + 1);
        sum.push(0.0);
        comp.push(0.0);
        nan_count.push(0);

        for (i, &x) in values.iter().enumerate() {
            if x.is_infinite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: i,
                    field: "daily_mean",
                });
            }
            if x.is_finite() {
                let s_prev = sum[i];
                let t = s_prev + x;
                let delta = if s_prev.abs() >= x.abs() {
                    (s_prev - t) + x
                } else {
                    (x - t) + s_prev
                };
                let c_next = comp[i] + delta;
                if !t.is_finite() || !delta.is_finite() || !c_next.is_finite() {
                    return Err(HeatwaveError::NonFiniteValue {
                        index: i,
                        field: "ehf_prefix_sum",
                    });
                }
                sum.push(t);
                comp.push(c_next);
                nan_count.push(nan_count[i]);
            } else {
                sum.push(sum[i]);
                comp.push(comp[i]);
                nan_count.push(nan_count[i] + 1);
            }
        }

        Ok(Self {
            sum,
            comp,
            nan_count,
        })
    }

    fn window_mean(&self, start: usize, end: usize) -> Result<f64, HeatwaveError> {
        if start >= end || self.nan_count[end] != self.nan_count[start] {
            return Ok(f64::NAN);
        }
        let total = (self.sum[end] - self.sum[start]) + (self.comp[end] - self.comp[start]);
        let mean = total / (end - start) as f64;
        if !total.is_finite() || !mean.is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: end.saturating_sub(1),
                field: "ehf_window_mean",
            });
        }
        Ok(mean)
    }
}

fn is_contiguous_daily(dates: &[i32]) -> bool {
    dates
        .windows(2)
        .all(|w| i64::from(w[1]) - i64::from(w[0]) == 1)
}

fn compute_ehf_on_grid(daily_mean: &[f64], t_95: f64) -> Result<EhfSeries, HeatwaveError> {
    if !t_95.is_finite() {
        return Err(HeatwaveError::InvalidParameter {
            name: "t_95",
            detail: format!("t_95 must be finite, got {t_95}"),
        });
    }

    let n = daily_mean.len();
    let prefix = MaskedPrefixSum::new(daily_mean)?;

    let mut dmi_3 = vec![f64::NAN; n];
    let mut dmi_30 = vec![f64::NAN; n];
    let mut ehi_sig = vec![f64::NAN; n];
    let mut ehi_accl = vec![f64::NAN; n];
    let mut ehf = vec![f64::NAN; n];

    for (i, slot) in dmi_3.iter_mut().enumerate().skip(2) {
        *slot = prefix.window_mean(i - 2, i + 1)?;
    }

    for i in 30..n {
        let m3 = dmi_3[i];
        let m30 = prefix.window_mean(i - 30, i)?;
        dmi_30[i] = m30;
        if m3.is_finite() && m30.is_finite() {
            let sig = m3 - t_95;
            if !sig.is_finite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: i,
                    field: "ehi_sig",
                });
            }
            let accl = m3 - m30;
            if !accl.is_finite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: i,
                    field: "ehi_accl",
                });
            }
            let accl_factor = if accl > 1.0 { accl } else { 1.0 };
            let val = sig * accl_factor;
            if !val.is_finite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: i,
                    field: "ehf",
                });
            }
            ehi_sig[i] = sig;
            ehi_accl[i] = accl;
            ehf[i] = val;
        }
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

/// Compute Nairn & Fawcett (2013/2015) Excess Heat Factor using backward daily indexing:
/// `DMI_3(i) = mean(T_{i-2..=i})` and `DMI_30(i) = mean(T_{i-30..=i-1})` for `i >= 30`,
/// giving `EHI_sig = DMI_3 - T_95`, `EHI_accl = DMI_3 - DMI_30`, and
/// `EHF = EHI_sig * max(1.0, EHI_accl)`.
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
        return compute_ehf_on_grid(&daily_mean, t_95);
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

    let full = compute_ehf_on_grid(&grid, t_95)?;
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

/// Detect contiguous heatwave events (`>= 3` consecutive calendar days with `ehf > 0.0`).
///
/// If `daily_hwmi` is provided, each event's `hwmi` field accumulates the finite daily
/// magnitude values across `[start_idx, end_idx]`; otherwise `hwmi` is set to `0.0`.
pub fn detect_ehf_events(
    dates: &[i32],
    ehf: &[f64],
    daily_hwmi: Option<&[f64]>,
) -> Result<Vec<HeatwaveEvent>, HeatwaveError> {
    if dates.len() != ehf.len() {
        return Err(HeatwaveError::LengthMismatch {
            dates: dates.len(),
            t_max: ehf.len(),
            t_min: ehf.len(),
        });
    }
    if let Some(hwmi) = daily_hwmi {
        if hwmi.len() != dates.len() {
            return Err(HeatwaveError::LengthMismatch {
                dates: dates.len(),
                t_max: ehf.len(),
                t_min: hwmi.len(),
            });
        }
    }
    for i in 1..dates.len() {
        if dates[i] <= dates[i - 1] {
            return Err(HeatwaveError::NonMonotonicDates {
                index: i,
                prev: dates[i - 1],
                curr: dates[i],
            });
        }
    }

    let mut events = Vec::new();
    let mut run_start: Option<usize> = None;

    let flush_run = |start: usize, end: usize, events: &mut Vec<HeatwaveEvent>| {
        let duration = end - start + 1;
        if duration < MIN_HEATWAVE_DURATION {
            return;
        }
        let mut peak_ehf = f64::NEG_INFINITY;
        let mut cumulative_ehf = 0.0;
        let mut hwmi_sum = 0.0;
        for idx in start..=end {
            let v = ehf[idx];
            if v > peak_ehf {
                peak_ehf = v;
            }
            cumulative_ehf += v;
            if let Some(hwmi) = daily_hwmi {
                let m = hwmi[idx];
                if m.is_finite() {
                    hwmi_sum += m;
                }
            }
        }
        events.push(HeatwaveEvent {
            start_idx: start,
            end_idx: end,
            duration,
            peak_ehf,
            cumulative_ehf,
            hwmi: hwmi_sum,
        });
    };

    for i in 0..ehf.len() {
        let active = ehf[i].is_finite() && ehf[i] > 0.0;
        if !active {
            if let Some(start) = run_start.take() {
                flush_run(start, i - 1, &mut events);
            }
            continue;
        }

        match run_start {
            None => run_start = Some(i),
            Some(start) => {
                if i64::from(dates[i]) - i64::from(dates[i - 1]) != 1 {
                    flush_run(start, i - 1, &mut events);
                    run_start = Some(i);
                }
            }
        }
    }

    if let Some(start) = run_start {
        flush_run(start, ehf.len() - 1, &mut events);
    }

    Ok(events)
}

/// Detected Russo et al. (2014) HWMI event (`>= 3` consecutive days with `t_max > T_90(d)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HwmiEvent {
    pub start_idx: usize,
    pub end_idx: usize,
    pub duration: usize,
    pub magnitude: f64,
    pub peak_t_max: f64,
}

/// Full HWMI reference thresholds, daily magnitudes, and detected threshold events.
#[derive(Debug, Clone, PartialEq)]
pub struct HwmiSeries {
    pub t_90_by_day: [f64; 366],
    pub t_25_ref: f64,
    pub t_75_ref: f64,
    pub daily_magnitude: Vec<f64>,
    pub events: Vec<HwmiEvent>,
    pub peak_hwmi: f64,
    pub total_hwmi: f64,
}

/// Compute Russo et al. (2014/2015) Heat Wave Magnitude Index daily (`T_90(d)` over a
/// 31-day centered calendar reference window and daily sub-heatwave magnitudes `M_d`
/// normalized by the 25th and 75th percentiles of baseline annual maximum `t_max`).
///
/// Returns [`HeatwaveError::DegenerateSpread`] if `T_75_ref == T_25_ref` (including
/// single-year or constant-maximum baselines).
pub fn compute_hwmi(
    series: &DailySeries,
    baseline: BaselineWindow,
) -> Result<HwmiSeries, HeatwaveError> {
    series.validate()?;
    baseline.validate()?;
    if series.is_empty() {
        return Err(HeatwaveError::InsufficientData {
            required: 1,
            actual: 0,
        });
    }

    let t_90_by_day = calendar_window_quantiles(&series.dates, &series.t_max, baseline, 0.90)?;

    let mut annual_max_by_year: BTreeMap<i32, f64> = BTreeMap::new();
    for (&day, &tmax) in series.dates.iter().zip(series.t_max.iter()) {
        if baseline.contains_day(day) && tmax.is_finite() {
            let (year, _, _) = days_to_date(day);
            annual_max_by_year
                .entry(year)
                .and_modify(|m| {
                    if tmax > *m {
                        *m = tmax;
                    }
                })
                .or_insert(tmax);
        }
    }

    let mut annual_maxima: Vec<f64> = annual_max_by_year.into_values().collect();
    if annual_maxima.is_empty() {
        return Err(HeatwaveError::InsufficientData {
            required: 1,
            actual: 0,
        });
    }

    annual_maxima.sort_unstable_by(f64::total_cmp);
    let t_25_ref = quantile_type7_sorted(&annual_maxima, 0.25)?;
    let t_75_ref = quantile_type7_sorted(&annual_maxima, 0.75)?;
    let iqr = t_75_ref - t_25_ref;
    if !iqr.is_finite() || iqr <= 0.0 {
        return Err(HeatwaveError::DegenerateSpread {
            detail: format!(
                "baseline annual-maxima interquartile range is non-positive ({t_75_ref} - {t_25_ref})"
            ),
        });
    }

    let mut daily_magnitude = Vec::with_capacity(series.len());
    for (idx, &tmax) in series.t_max.iter().enumerate() {
        if !tmax.is_finite() {
            daily_magnitude.push(f64::NAN);
        } else if tmax > t_25_ref {
            let mag = (tmax - t_25_ref) / iqr;
            if !mag.is_finite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: idx,
                    field: "hwmi_magnitude",
                });
            }
            daily_magnitude.push(mag);
        } else {
            daily_magnitude.push(0.0);
        }
    }

    let mut events = Vec::new();
    let mut run_start: Option<usize> = None;

    let flush_hwmi = |start: usize, end: usize, events: &mut Vec<HwmiEvent>| {
        let duration = end - start + 1;
        if duration < MIN_HEATWAVE_DURATION {
            return;
        }
        let mut magnitude = 0.0;
        let mut peak_t_max = f64::NEG_INFINITY;
        for (&m, &tmax) in daily_magnitude[start..=end]
            .iter()
            .zip(&series.t_max[start..=end])
        {
            magnitude += m;
            if tmax > peak_t_max {
                peak_t_max = tmax;
            }
        }
        events.push(HwmiEvent {
            start_idx: start,
            end_idx: end,
            duration,
            magnitude,
            peak_t_max,
        });
    };

    for i in 0..series.len() {
        let tmax = series.t_max[i];
        let t90 = t_90_by_day[calendar_day_366(series.dates[i])];
        let active = tmax.is_finite() && t90.is_finite() && tmax > t90;
        if !active {
            if let Some(start) = run_start.take() {
                flush_hwmi(start, i - 1, &mut events);
            }
            continue;
        }

        match run_start {
            None => run_start = Some(i),
            Some(start) => {
                if i64::from(series.dates[i]) - i64::from(series.dates[i - 1]) != 1 {
                    flush_hwmi(start, i - 1, &mut events);
                    run_start = Some(i);
                }
            }
        }
    }

    if let Some(start) = run_start {
        flush_hwmi(start, series.len() - 1, &mut events);
    }

    let peak_hwmi = events.iter().map(|e| e.magnitude).fold(0.0_f64, f64::max);
    let total_hwmi = events.iter().map(|e| e.magnitude).sum();

    Ok(HwmiSeries {
        t_90_by_day,
        t_25_ref,
        t_75_ref,
        daily_magnitude,
        events,
        peak_hwmi,
        total_hwmi,
    })
}

/// Run both EHF and HWMI kernels and return EHF heatwave events annotated with event HWMI.
pub fn detect_heatwaves(
    series: &DailySeries,
    baseline: BaselineWindow,
) -> Result<(EhfSeries, HwmiSeries, Vec<HeatwaveEvent>), HeatwaveError> {
    let ehf = compute_ehf_series(series, baseline)?;
    let hwmi = compute_hwmi(series, baseline)?;
    let events = detect_ehf_events(&series.dates, &ehf.ehf, Some(&hwmi.daily_magnitude))?;
    Ok((ehf, hwmi, events))
}
