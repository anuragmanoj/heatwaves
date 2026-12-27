use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;

use crate::io::days_to_date;
use crate::stats::{erfc, median_in_place};
use crate::{DailySeries, HeatwaveError, TrendResult};

/// Minimum number of finite observations required for Mann-Kendall and Theil-Sen tests.
pub const MIN_TREND_POINTS: usize = 3;

/// Detailed Mann-Kendall rank-correlation summary with tie-corrected variance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MannKendallSummary {
    pub s_stat: f64,
    pub tau: f64,
    pub var_s: f64,
    pub z_stat: f64,
    pub p_value: f64,
    pub n: usize,
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Compute the tie-corrected Mann-Kendall statistic `S`, Kendall's `tau`, tie-adjusted
/// `Var(S)`, continuity-corrected normal `Z`, and two-sided `p`-value.
///
/// `NaN` values are skipped; `+/-inf` returns [`HeatwaveError::NonFiniteValue`].
/// Series with fewer than 3 finite values or all identical values return
/// [`HeatwaveError::InsufficientData`].
pub fn mann_kendall(values: &[f64]) -> Result<MannKendallSummary, HeatwaveError> {
    let mut clean = Vec::with_capacity(values.len());
    for (idx, &v) in values.iter().enumerate() {
        if v.is_infinite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "values",
            });
        }
        if v.is_finite() {
            clean.push(normalize_zero(v));
        }
    }

    let n = clean.len();
    if n < MIN_TREND_POINTS {
        return Err(HeatwaveError::InsufficientData {
            required: MIN_TREND_POINTS,
            actual: n,
        });
    }

    let mut s: i128 = 0;
    for i in 0..n {
        let xi = clean[i];
        for &xj in &clean[i + 1..] {
            if xj > xi {
                s += 1;
            } else if xj < xi {
                s -= 1;
            }
        }
    }

    let mut sorted = clean;
    sorted.sort_unstable_by(f64::total_cmp);

    let mut tie_term: i128 = 0;
    let mut run_len: usize = 1;
    for i in 1..n {
        if sorted[i] == sorted[i - 1] {
            run_len += 1;
        } else {
            if run_len > 1 {
                let t = run_len as i128;
                tie_term += t * (t - 1) * (2 * t + 5);
            }
            run_len = 1;
        }
    }
    if run_len > 1 {
        let t = run_len as i128;
        tie_term += t * (t - 1) * (2 * t + 5);
    }

    let n128 = n as i128;
    let total_term = n128 * (n128 - 1) * (2 * n128 + 5);
    let var_num = total_term - tie_term;
    if var_num <= 0 {
        return Err(HeatwaveError::InsufficientData {
            required: 2,
            actual: 1,
        });
    }

    let var_s = (var_num as f64) / 18.0;
    let s_stat = s as f64;
    let n_pairs = 0.5 * (n as f64) * ((n - 1) as f64);
    let tau = s_stat / n_pairs;

    let z_stat = if s > 0 {
        ((s - 1) as f64) / var_s.sqrt()
    } else if s < 0 {
        ((s + 1) as f64) / var_s.sqrt()
    } else {
        0.0
    };
    let p_value = erfc(z_stat.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0);

    Ok(MannKendallSummary {
        s_stat,
        tau,
        var_s,
        z_stat,
        p_value,
        n,
    })
}

fn reserve_slopes(n_pairs: usize) -> Result<Vec<f64>, HeatwaveError> {
    let mut slopes = Vec::new();
    slopes
        .try_reserve_exact(n_pairs)
        .map_err(|_| HeatwaveError::InvalidParameter {
            name: "values",
            detail: format!("unable to allocate buffer for {n_pairs} pairwise slopes"),
        })?;
    Ok(slopes)
}

/// Compute the exact Theil-Sen median pairwise slope and Hodges-Lehmann intercept
/// `median(x_i - slope * t_i)` in `O(N^2)` expected time via quickselect.
///
/// Requires finite strictly increasing `times` and equal-length finite `values` with `N >= 3`.
pub fn theil_sen_indexed(times: &[f64], values: &[f64]) -> Result<(f64, f64), HeatwaveError> {
    if times.len() != values.len() {
        return Err(HeatwaveError::LengthMismatch {
            dates: times.len(),
            t_max: values.len(),
            t_min: values.len(),
        });
    }
    let n = values.len();
    if n < MIN_TREND_POINTS {
        return Err(HeatwaveError::InsufficientData {
            required: MIN_TREND_POINTS,
            actual: n,
        });
    }

    for i in 0..n {
        if !times[i].is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: i,
                field: "times",
            });
        }
        if !values[i].is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: i,
                field: "values",
            });
        }
        if i > 0 && times[i] <= times[i - 1] {
            return Err(HeatwaveError::InvalidParameter {
                name: "times",
                detail: format!(
                    "times must be strictly increasing at index {i}: {} <= {}",
                    times[i],
                    times[i - 1]
                ),
            });
        }
    }

    let n_pairs =
        n.checked_mul(n - 1)
            .map(|v| v / 2)
            .ok_or_else(|| HeatwaveError::InvalidParameter {
                name: "values",
                detail: "series too large to form pairwise slopes".to_string(),
            })?;
    let mut slopes = reserve_slopes(n_pairs)?;

    for i in 0..n {
        let ti = times[i];
        let xi = values[i];
        for j in (i + 1)..n {
            let dt = times[j] - ti;
            let slope = (values[j] - xi) / dt;
            if !dt.is_finite() || dt <= 0.0 || !slope.is_finite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: j,
                    field: "slope",
                });
            }
            slopes.push(slope);
        }
    }

    let sen_slope = median_in_place(&mut slopes)?;
    let mut intercepts = Vec::with_capacity(n);
    for (idx, (&t, &x)) in times.iter().zip(values.iter()).enumerate() {
        let b = x - sen_slope * t;
        if !b.is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "intercept",
            });
        }
        intercepts.push(b);
    }
    let intercept = median_in_place(&mut intercepts)?;

    Ok((sen_slope, intercept))
}

/// Combined tie-corrected Mann-Kendall and Theil-Sen trend analysis for an evenly indexed
/// series `t = 0, 1, ..., n - 1` (`NaN` values are masked while preserving original indices).
pub fn mann_kendall_theil_sen(values: &[f64]) -> Result<TrendResult, HeatwaveError> {
    let mut times = Vec::with_capacity(values.len());
    let mut clean = Vec::with_capacity(values.len());

    for (idx, &v) in values.iter().enumerate() {
        if v.is_infinite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "values",
            });
        }
        if v.is_finite() {
            times.push(idx as f64);
            clean.push(normalize_zero(v));
        }
    }

    let mk = mann_kendall(&clean)?;
    let (sen_slope, intercept) = theil_sen_indexed(&times, &clean)?;

    Ok(TrendResult {
        tau: mk.tau,
        s_stat: mk.s_stat,
        p_value: mk.p_value,
        sen_slope,
        intercept,
    })
}

/// Combined tie-corrected Mann-Kendall and Theil-Sen trend analysis on explicit strictly
/// increasing `times` (`NaN` values in `values` are skipped alongside their timestamps).
pub fn mann_kendall_theil_sen_xy(
    times: &[f64],
    values: &[f64],
) -> Result<TrendResult, HeatwaveError> {
    if times.len() != values.len() {
        return Err(HeatwaveError::LengthMismatch {
            dates: times.len(),
            t_max: values.len(),
            t_min: values.len(),
        });
    }

    let mut clean_t = Vec::with_capacity(values.len());
    let mut clean_x = Vec::with_capacity(values.len());
    let mut prev_t: Option<f64> = None;

    for (idx, (&t, &v)) in times.iter().zip(values.iter()).enumerate() {
        if !t.is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "times",
            });
        }
        if let Some(pt) = prev_t {
            if t <= pt {
                return Err(HeatwaveError::InvalidParameter {
                    name: "times",
                    detail: format!(
                        "times must be strictly increasing at index {idx}: {t} <= {pt}"
                    ),
                });
            }
        }
        prev_t = Some(t);

        if v.is_infinite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "values",
            });
        }
        if v.is_finite() {
            clean_t.push(t);
            clean_x.push(normalize_zero(v));
        }
    }

    let mk = mann_kendall(&clean_x)?;
    let (sen_slope, intercept) = theil_sen_indexed(&clean_t, &clean_x)?;

    Ok(TrendResult {
        tau: mk.tau,
        s_stat: mk.s_stat,
        p_value: mk.p_value,
        sen_slope,
        intercept,
    })
}

/// Aggregate annual maximum finite `t_max` per calendar year in ascending year order.
pub fn annual_maxima(series: &DailySeries) -> Result<(Vec<i32>, Vec<f64>), HeatwaveError> {
    series.validate()?;
    let mut by_year: BTreeMap<i32, f64> = BTreeMap::new();
    for (&day, &tmax) in series.dates.iter().zip(series.t_max.iter()) {
        if tmax.is_finite() {
            let (year, _, _) = days_to_date(day);
            by_year
                .entry(year)
                .and_modify(|m| {
                    if tmax > *m {
                        *m = tmax;
                    }
                })
                .or_insert(tmax);
        }
    }

    let mut years = Vec::with_capacity(by_year.len());
    let mut maxima = Vec::with_capacity(by_year.len());
    for (y, m) in by_year {
        years.push(y);
        maxima.push(m);
    }
    Ok((years, maxima))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_slopes_fails_cleanly_on_capacity_overflow() {
        assert!(matches!(
            reserve_slopes(usize::MAX / 4),
            Err(HeatwaveError::InvalidParameter { name: "values", .. })
        ));
    }
}
