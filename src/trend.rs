use std::f64::consts::FRAC_1_SQRT_2;

use crate::stats::erfc;
use crate::HeatwaveError;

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
