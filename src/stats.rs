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
    if frac == 0.0 || v_lo == v_hi {
        return Ok(v_lo);
    }
    if frac == 1.0 {
        return Ok(v_hi);
    }
    if (v_lo < 0.0) != (v_hi < 0.0) {
        Ok((1.0 - frac) * v_lo + frac * v_hi)
    } else {
        Ok(v_lo + frac * (v_hi - v_lo))
    }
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
        Ok(lower.midpoint(upper))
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

/// Configuration parameters for the bounded Nelder-Mead simplex optimizer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NelderMeadConfig {
    pub max_iter: usize,
    pub f_tol: f64,
    pub x_tol: f64,
    pub alpha: f64,
    pub gamma: f64,
    pub rho: f64,
    pub sigma: f64,
}

impl Default for NelderMeadConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            f_tol: 1e-12,
            x_tol: 1e-10,
            alpha: 1.0,
            gamma: 2.0,
            rho: 0.5,
            sigma: 0.5,
        }
    }
}

/// Output of a Nelder-Mead optimization run.
#[derive(Debug, Clone, PartialEq)]
pub struct NelderMeadResult {
    pub params: Vec<f64>,
    pub value: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Clone)]
struct Vertex {
    x: Vec<f64>,
    val: f64,
}

fn validate_nelder_mead_inputs(
    initial: &[f64],
    steps: &[f64],
    config: NelderMeadConfig,
) -> Result<(), HeatwaveError> {
    if initial.is_empty() {
        return Err(HeatwaveError::InvalidParameter {
            name: "initial",
            detail: "parameter vector must be non-empty".to_string(),
        });
    }
    if steps.len() != initial.len() {
        return Err(HeatwaveError::InvalidParameter {
            name: "steps",
            detail: format!(
                "steps length ({}) must match initial length ({})",
                steps.len(),
                initial.len()
            ),
        });
    }
    for (i, &v) in initial.iter().enumerate() {
        if !v.is_finite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: i,
                field: "initial",
            });
        }
    }
    for (i, &s) in steps.iter().enumerate() {
        if !s.is_finite() || s == 0.0 {
            return Err(HeatwaveError::InvalidParameter {
                name: "steps",
                detail: format!("step[{i}] must be finite and non-zero, got {s}"),
            });
        }
        let shifted = initial[i] + s;
        if !shifted.is_finite() || shifted == initial[i] {
            return Err(HeatwaveError::InvalidParameter {
                name: "steps",
                detail: format!("initial[{i}] + step[{i}] overflows or rounds away"),
            });
        }
    }
    if config.max_iter == 0
        || !config.f_tol.is_finite()
        || config.f_tol < 0.0
        || !config.x_tol.is_finite()
        || config.x_tol < 0.0
        || !config.alpha.is_finite()
        || config.alpha <= 0.0
        || !config.gamma.is_finite()
        || config.gamma <= 1.0
        || !config.rho.is_finite()
        || config.rho <= 0.0
        || config.rho >= 1.0
        || !config.sigma.is_finite()
        || config.sigma <= 0.0
        || config.sigma >= 1.0
    {
        return Err(HeatwaveError::InvalidParameter {
            name: "config",
            detail: "invalid Nelder-Mead configuration parameters".to_string(),
        });
    }
    Ok(())
}

/// Minimize `objective` starting from `initial` with per-axis initial simplex offsets `steps`.
///
/// Infeasible points may return `f64::INFINITY` or `f64::NAN` (mapped to `+inf`).
pub fn nelder_mead<F>(
    initial: &[f64],
    steps: &[f64],
    config: NelderMeadConfig,
    mut objective: F,
) -> Result<NelderMeadResult, HeatwaveError>
where
    F: FnMut(&[f64]) -> f64,
{
    validate_nelder_mead_inputs(initial, steps, config)?;

    let dim = initial.len();
    let mut eval = |p: &[f64]| -> f64 {
        let v = objective(p);
        if v.is_nan() {
            f64::INFINITY
        } else {
            v
        }
    };

    let mut simplex = Vec::with_capacity(dim + 1);
    simplex.push(Vertex {
        x: initial.to_vec(),
        val: eval(initial),
    });
    for j in 0..dim {
        let mut x = initial.to_vec();
        x[j] += steps[j];
        let val = eval(&x);
        simplex.push(Vertex { x, val });
    }

    if simplex.iter().all(|v| !v.val.is_finite()) {
        return Err(HeatwaveError::ConvergenceFailed {
            detail: "initial simplex has no finite feasible vertices".to_string(),
        });
    }

    let mut centroid = vec![0.0; dim];
    let mut reflected = vec![0.0; dim];
    let mut trial = vec![0.0; dim];
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..config.max_iter {
        simplex.sort_by(|a, b| a.val.total_cmp(&b.val));

        if simplex[0].val == f64::NEG_INFINITY {
            return Err(HeatwaveError::ConvergenceFailed {
                detail: "objective diverged to -infinity".to_string(),
            });
        }

        if simplex[0].val.is_finite() && simplex[dim].val.is_finite() {
            let f_spread = (simplex[dim].val - simplex[0].val).abs();
            let mut x_spread = 0.0_f64;
            for v in &simplex[1..] {
                for j in 0..dim {
                    x_spread = x_spread.max((v.x[j] - simplex[0].x[j]).abs());
                }
            }
            if f_spread <= config.f_tol && x_spread <= config.x_tol {
                converged = true;
                iterations = iter;
                break;
            }
        }

        iterations = iter + 1;

        centroid.fill(0.0);
        for v in &simplex[..dim] {
            for (c, &xj) in centroid.iter_mut().zip(&v.x) {
                *c += xj;
            }
        }
        let inv_dim = 1.0 / dim as f64;
        for c in &mut centroid {
            *c *= inv_dim;
        }

        for j in 0..dim {
            reflected[j] = centroid[j] + config.alpha * (centroid[j] - simplex[dim].x[j]);
        }
        let f_r = eval(&reflected);

        if f_r < simplex[0].val {
            for j in 0..dim {
                trial[j] = centroid[j] + config.gamma * (reflected[j] - centroid[j]);
            }
            let f_e = eval(&trial);
            if f_e < f_r {
                simplex[dim].x.copy_from_slice(&trial);
                simplex[dim].val = f_e;
            } else {
                simplex[dim].x.copy_from_slice(&reflected);
                simplex[dim].val = f_r;
            }
        } else if f_r < simplex[dim - 1].val {
            simplex[dim].x.copy_from_slice(&reflected);
            simplex[dim].val = f_r;
        } else {
            let mut accepted = false;
            if f_r < simplex[dim].val {
                for j in 0..dim {
                    trial[j] = centroid[j] + config.rho * (reflected[j] - centroid[j]);
                }
                let f_c = eval(&trial);
                if f_c <= f_r {
                    simplex[dim].x.copy_from_slice(&trial);
                    simplex[dim].val = f_c;
                    accepted = true;
                }
            } else {
                for j in 0..dim {
                    trial[j] = centroid[j] + config.rho * (simplex[dim].x[j] - centroid[j]);
                }
                let f_c = eval(&trial);
                if f_c < simplex[dim].val {
                    simplex[dim].x.copy_from_slice(&trial);
                    simplex[dim].val = f_c;
                    accepted = true;
                }
            }

            if !accepted {
                let best_x = simplex[0].x.clone();
                for v in &mut simplex[1..] {
                    for (xj, &bx) in v.x.iter_mut().zip(&best_x) {
                        *xj = bx + config.sigma * (*xj - bx);
                    }
                    v.val = eval(&v.x);
                }
            }
        }
    }

    simplex.sort_by(|a, b| a.val.total_cmp(&b.val));
    if !simplex[0].val.is_finite() {
        return Err(HeatwaveError::ConvergenceFailed {
            detail: "optimizer ended without a finite feasible solution".to_string(),
        });
    }

    if !converged && simplex[dim].val.is_finite() {
        let f_spread = (simplex[dim].val - simplex[0].val).abs();
        let mut x_spread = 0.0_f64;
        for v in &simplex[1..] {
            for j in 0..dim {
                x_spread = x_spread.max((v.x[j] - simplex[0].x[j]).abs());
            }
        }
        if f_spread <= config.f_tol && x_spread <= config.x_tol {
            converged = true;
        }
    }

    Ok(NelderMeadResult {
        params: simplex[0].x.clone(),
        value: simplex[0].val,
        iterations,
        converged,
    })
}
