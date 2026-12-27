use crate::stats::{nelder_mead, NelderMeadConfig};
use crate::{GpdFit, HeatwaveError};

/// Minimum number of threshold exceedances required for stable GPD MLE estimation.
pub const MIN_EXCEEDANCES: usize = 10;

/// Crossover threshold `|xi| < XI_EXP_EPS` where GPD log-likelihood evaluates via the
/// smooth exponential (`xi -> 0`) limit.
pub const XI_EXP_EPS: f64 = 1e-7;

/// Lower shape bound preventing unbounded likelihood explosion at `xi <= -1.0`.
const MIN_XI: f64 = -0.99;

/// Strict interior tolerance for the GPD support condition `1 + xi * y / sigma > 0`.
const SUPPORT_EPS: f64 = 1e-12;

/// Extract strictly positive Peaks-Over-Threshold exceedances `y_j = x_j - threshold > 0`.
///
/// `NaN` values in `values` are skipped; `+/-inf` values and non-finite `threshold` return errors.
pub fn extract_exceedances(values: &[f64], threshold: f64) -> Result<Vec<f64>, HeatwaveError> {
    if !threshold.is_finite() {
        return Err(HeatwaveError::InvalidParameter {
            name: "threshold",
            detail: format!("threshold must be finite, got {threshold}"),
        });
    }

    let mut exceedances = Vec::new();
    for (idx, &v) in values.iter().enumerate() {
        if v.is_infinite() {
            return Err(HeatwaveError::NonFiniteValue {
                index: idx,
                field: "values",
            });
        }
        if v.is_finite() && v > threshold {
            let y = v - threshold;
            if !y.is_finite() {
                return Err(HeatwaveError::NonFiniteValue {
                    index: idx,
                    field: "exceedance",
                });
            }
            if y > 0.0 {
                exceedances.push(y);
            }
        }
    }

    Ok(exceedances)
}

/// Evaluate the Generalized Pareto log-likelihood at `(sigma, xi)` for positive `exceedances`.
///
/// Enforces `sigma > 0`, `xi > -0.99`, and `1 + xi * y_j / sigma > 0` for every exceedance.
/// Uses the smooth `xi -> 0` exponential limit when `|xi| < XI_EXP_EPS` and `|xi * max(y/sigma)| < 1e-4`.
pub fn gpd_log_likelihood(exceedances: &[f64], sigma: f64, xi: f64) -> Option<f64> {
    if exceedances.is_empty()
        || !sigma.is_finite()
        || sigma <= 0.0
        || !xi.is_finite()
        || xi <= MIN_XI
    {
        return None;
    }

    let mut max_z = 0.0_f64;
    for &y in exceedances {
        if !y.is_finite() || y <= 0.0 {
            return None;
        }
        let z = y / sigma;
        if !z.is_finite() {
            return None;
        }
        let arg = xi * z;
        if !arg.is_finite() || 1.0 + arg <= SUPPORT_EPS {
            return None;
        }
        if z > max_z {
            max_z = z;
        }
    }

    let k = exceedances.len() as f64;
    let ll = if xi == 0.0 {
        let mut sum_z = 0.0;
        for &y in exceedances {
            sum_z += y / sigma;
        }
        -k * sigma.ln() - sum_z
    } else if xi.abs() < XI_EXP_EPS && (xi * max_z).abs() < 1e-4 {
        let mut sum_term = 0.0;
        for &y in exceedances {
            let z = y / sigma;
            let xz = xi * z;
            sum_term += z + xz - 0.5 * (xz * z);
        }
        -k * sigma.ln() - sum_term
    } else {
        let mut sum_log = 0.0;
        for &y in exceedances {
            let arg = xi * (y / sigma);
            sum_log += arg.ln_1p();
        }
        -k * sigma.ln() - (1.0 + 1.0 / xi) * sum_log
    };

    if ll.is_finite() {
        Some(ll)
    } else {
        None
    }
}

/// Compute a feasible Hosking & Wallis (1987) Method-of-Moments initializer `(sigma_0, xi_0)`
/// for positive exceedances.
pub fn gpd_mom_initial(exceedances: &[f64]) -> Result<(f64, f64), HeatwaveError> {
    if exceedances.len() < 2 {
        return Err(HeatwaveError::ConvergenceFailed {
            detail: format!(
                "need at least 2 exceedances for Method-of-Moments, got {}",
                exceedances.len()
            ),
        });
    }

    let mut mean = 0.0;
    let mut m2 = 0.0;
    let mut max_y = 0.0_f64;
    for (idx, &y) in exceedances.iter().enumerate() {
        if !y.is_finite() || y <= 0.0 {
            return Err(HeatwaveError::ConvergenceFailed {
                detail: format!("non-positive or non-finite exceedance at index {idx}: {y}"),
            });
        }
        if y > max_y {
            max_y = y;
        }
        let count = (idx + 1) as f64;
        let delta = y - mean;
        mean += delta / count;
        let delta2 = y - mean;
        m2 += delta * delta2;
    }

    let var = m2 / (exceedances.len() - 1) as f64;
    if !mean.is_finite() || mean <= 0.0 || !var.is_finite() || var <= 0.0 {
        return Err(HeatwaveError::ConvergenceFailed {
            detail: "degenerate zero-variance exceedances cannot be fit to GPD".to_string(),
        });
    }

    let ratio = (mean * mean) / var;
    let mut xi0 = (0.5 * (1.0 - ratio)).clamp(-0.45, 2.0);
    let mut sigma0 = 0.5 * mean * (1.0 + ratio);
    if !sigma0.is_finite() || sigma0 <= 0.0 {
        sigma0 = mean;
    }
    if xi0 < 0.0 {
        let min_sigma = (-xi0 * max_y) * 1.15 + 1e-9;
        if sigma0 < min_sigma {
            sigma0 = min_sigma;
        }
    }

    if gpd_log_likelihood(exceedances, sigma0, xi0).is_some() {
        Ok((sigma0, xi0))
    } else if gpd_log_likelihood(exceedances, mean, 0.0).is_some() {
        xi0 = 0.0;
        Ok((mean, xi0))
    } else {
        Err(HeatwaveError::ConvergenceFailed {
            detail: "unable to find feasible initial GPD parameters".to_string(),
        })
    }
}

/// Fit a Generalized Pareto Distribution by Maximum Likelihood directly to positive
/// threshold `exceedances` (`y_j = x_j - threshold > 0`).
///
/// Uses Method-of-Moments initialization and Nelder-Mead simplex optimization in
/// `(ln(sigma), xi)` with a fallback restart at the exponential MLE `(ln(mean), 0)`.
/// Returns [`HeatwaveError::ConvergenceFailed`] when `k < 10`, exceedances are degenerate,
/// or optimization fails to converge inside the valid GPD support.
pub fn fit_gpd_exceedances(exceedances: &[f64], threshold: f64) -> Result<GpdFit, HeatwaveError> {
    if !threshold.is_finite() {
        return Err(HeatwaveError::InvalidParameter {
            name: "threshold",
            detail: format!("threshold must be finite, got {threshold}"),
        });
    }
    if exceedances.len() < MIN_EXCEEDANCES {
        return Err(HeatwaveError::ConvergenceFailed {
            detail: format!(
                "GPD MLE requires at least {MIN_EXCEEDANCES} exceedances, got {}",
                exceedances.len()
            ),
        });
    }

    let (sigma0, xi0) = gpd_mom_initial(exceedances)?;
    let mut mean_y = 0.0;
    for (idx, &y) in exceedances.iter().enumerate() {
        mean_y += (y - mean_y) / (idx + 1) as f64;
    }
    let exp_ll = gpd_log_likelihood(exceedances, mean_y, 0.0).ok_or_else(|| {
        HeatwaveError::ConvergenceFailed {
            detail: "exponential baseline log-likelihood is non-finite".to_string(),
        }
    })?;

    let cfg = NelderMeadConfig::default();
    let steps = [0.1, 0.1];
    let objective = |p: &[f64]| -> f64 {
        let log_sigma = p[0];
        let xi = p[1];
        if !log_sigma.is_finite() || !xi.is_finite() || log_sigma.abs() > 300.0 {
            return f64::INFINITY;
        }
        let sigma = log_sigma.exp();
        match gpd_log_likelihood(exceedances, sigma, xi) {
            Some(ll) if ll.is_finite() => -ll,
            _ => f64::INFINITY,
        }
    };

    let primary = nelder_mead(&[sigma0.ln(), xi0], &steps, cfg, objective).ok();
    let need_fallback = match &primary {
        Some(res) => !res.converged || (-res.value) < exp_ll - 1e-9,
        None => true,
    };

    let best = if need_fallback {
        let fallback = nelder_mead(&[mean_y.ln(), 0.0], &steps, cfg, objective).ok();
        match (primary, fallback) {
            (Some(a), Some(b)) => match (a.converged, b.converged) {
                (true, true) => {
                    if b.value < a.value {
                        b
                    } else {
                        a
                    }
                }
                (true, false) => a,
                (false, true) => b,
                (false, false) => {
                    return Err(HeatwaveError::ConvergenceFailed {
                        detail: "Nelder-Mead did not converge within iteration budget".to_string(),
                    });
                }
            },
            (Some(a), None) if a.converged => a,
            (None, Some(b)) if b.converged => b,
            _ => {
                return Err(HeatwaveError::ConvergenceFailed {
                    detail: "Nelder-Mead failed to find a converged GPD solution".to_string(),
                });
            }
        }
    } else {
        primary.expect("primary result present when fallback not needed")
    };

    let mut sigma = best.params[0].exp();
    let mut xi = best.params[1];
    let mut ll = gpd_log_likelihood(exceedances, sigma, xi).ok_or_else(|| {
        HeatwaveError::ConvergenceFailed {
            detail: "fitted GPD parameters violate support condition 1 + xi * y / sigma > 0"
                .to_string(),
        }
    })?;

    if xi.abs() < 1e-6 && exp_ll >= ll {
        xi = 0.0;
        sigma = mean_y;
        ll = exp_ll;
    }

    if ll < exp_ll - 1e-9 {
        return Err(HeatwaveError::ConvergenceFailed {
            detail: format!(
                "fitted log-likelihood ({ll}) is strictly below exponential baseline ({exp_ll})"
            ),
        });
    }

    Ok(GpdFit {
        xi,
        sigma,
        threshold,
        n_exceedances: exceedances.len(),
        log_likelihood: ll,
    })
}

/// Extract exceedances above `threshold` and fit a Peaks-Over-Threshold GPD MLE.
pub fn fit_pot_gpd(values: &[f64], threshold: f64) -> Result<GpdFit, HeatwaveError> {
    let exceedances = extract_exceedances(values, threshold)?;
    fit_gpd_exceedances(&exceedances, threshold)
}
