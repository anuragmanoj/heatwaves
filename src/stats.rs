use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

use crate::io::calendar_day_366;
use crate::{BaselineWindow, HeatwaveError};

/// Compute a Hyndman-Fan Type-7 quantile from an already-sorted non-empty slice of finite values.
pub fn quantile_type7_sorted(sorted: &[f64], p: f64) -> Result<f64, HeatwaveError> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(HeatwaveError::InvalidParameter {
            name: "p",
            detail: format!("probability must be in [0, 1], got {p}"),
        });
    }
    if sorted.is_empty() {
        return Err(HeatwaveError::InsufficientData {
            required: 1,
            actual: 0,
        });
    }
    if sorted.len() == 1 {
        let v = sorted[0];
        if !v.is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: 0,
                field: "sorted",
            });
        }
        return Ok(v);
    }

    let n = sorted.len();
    let h = p * (n - 1) as f64;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - lo as f64;

    let v_lo = sorted[lo];
    let v_hi = sorted[hi];
    if !v_lo.is_finite() {
        return Err(HeatwaveError::NonFiniteValue {
            index: lo,
            field: "sorted",
        });
    }
    if !v_hi.is_finite() {
        return Err(HeatwaveError::NonFiniteValue {
            index: hi,
            field: "sorted",
        });
    }
    Ok(v_lo + frac * (v_hi - v_lo))
}

/// Compute a Hyndman-Fan Type-7 quantile from an unsorted slice, ignoring `NaN` values
/// and rejecting `+/-inf`.
pub fn quantile_type7(values: &[f64], p: f64) -> Result<f64, HeatwaveError> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(HeatwaveError::InvalidParameter {
            name: "p",
            detail: format!("probability must be in [0, 1], got {p}"),
        });
    }

    let mut clean = Vec::with_capacity(values.len());
    for (idx, &v) in values.iter().enumerate() {
        if v.is_infinite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "values",
            });
        }
        if v.is_finite() {
            clean.push(v);
        }
    }
    if clean.is_empty() {
        return Err(HeatwaveError::InsufficientData {
            required: 1,
            actual: 0,
        });
    }

    clean.sort_unstable_by(f64::total_cmp);
    quantile_type7_sorted(&clean, p)
}

/// Compute the exact median of finite values in-place in `O(N)` expected time via quickselect.
/// Rejects `NaN` and `+/-inf` elements.
pub fn median_in_place(values: &mut [f64]) -> Result<f64, HeatwaveError> {
    if values.is_empty() {
        return Err(HeatwaveError::InsufficientData {
            required: 1,
            actual: 0,
        });
    }
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "values",
            });
        }
    }

    let n = values.len();
    let mid = n / 2;
    let (_, &mut upper, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        Ok(upper)
    } else {
        let lower = values[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Ok(0.5 * (lower + upper))
    }
}

/// Compute per-calendar-day (`0..366`) Type-7 quantiles over a circular centered window
/// (`2 * window_half_width + 1` days) restricted to the inclusive [`BaselineWindow`].
///
/// Calendar slots whose centered window has no finite baseline observations receive `f64::NAN`.
/// Returns [`HeatwaveError::InsufficientData`] if zero finite baseline observations exist.
pub fn calendar_window_quantiles(
    dates: &[i32],
    values: &[f64],
    baseline: BaselineWindow,
    p: f64,
) -> Result<[f64; 366], HeatwaveError> {
    if dates.len() != values.len() {
        return Err(HeatwaveError::LengthMismatch {
            dates: dates.len(),
            t_max: values.len(),
            t_min: values.len(),
        });
    }
    baseline.validate()?;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(HeatwaveError::InvalidParameter {
            name: "p",
            detail: format!("probability must be in [0, 1], got {p}"),
        });
    }

    let mut buckets: Vec<Vec<f64>> = (0..366).map(|_| Vec::new()).collect();
    let mut total_baseline = 0usize;

    for (idx, (&day, &val)) in dates.iter().zip(values.iter()).enumerate() {
        if val.is_infinite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "values",
            });
        }
        if baseline.contains_day(day) && val.is_finite() {
            buckets[calendar_day_366(day)].push(val);
            total_baseline += 1;
        }
    }

    if total_baseline == 0 {
        return Err(HeatwaveError::InsufficientData {
            required: 1,
            actual: 0,
        });
    }

    let w = baseline.window_half_width;
    let span = 2 * w + 1;
    let mut out = [f64::NAN; 366];
    let mut window_vals = Vec::new();

    for (cal_day, slot) in out.iter_mut().enumerate() {
        window_vals.clear();
        for offset in 0..span {
            let idx = (cal_day + 366 - w + offset) % 366;
            window_vals.extend_from_slice(&buckets[idx]);
        }
        if !window_vals.is_empty() {
            window_vals.sort_unstable_by(f64::total_cmp);
            *slot = quantile_type7_sorted(&window_vals, p)?;
        }
    }

    Ok(out)
}

/// Complementary error function `erfc(x) = (2 / sqrt(pi)) * integral_x^inf exp(-t^2) dt`.
///
/// Uses Kummer's positive-term series for `|x| <= 1.5` (zero cancellation) and Laplace's
/// continued fraction via modified Lentz's method for `|x| > 1.5`.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x >= 27.5 {
        return 0.0;
    }

    if x <= 1.5 {
        let x2 = x * x;
        let two_x2 = 2.0 * x2;
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..=200 {
            term *= two_x2 / (2 * k + 1) as f64;
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        let erf_val = FRAC_2_SQRT_PI * (-x2).exp() * x * sum;
        return (1.0 - erf_val).max(0.0);
    }

    let mut f = x;
    let mut c = x;
    let mut d = 0.0;
    for k in 1..=300 {
        let a = 0.5 * k as f64;
        d = 1.0 / (x + a * d);
        c = x + a / c;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    (0.5 * FRAC_2_SQRT_PI) * (-x * x).exp() / f
}

/// Standard normal cumulative distribution function `Phi(x)`.
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x * FRAC_1_SQRT_2)
}
