use crate::HeatwaveError;

/// Minimum number of threshold exceedances required for stable GPD MLE estimation.
pub const MIN_EXCEEDANCES: usize = 10;

/// Crossover threshold `|xi| < XI_EXP_EPS` where GPD log-likelihood evaluates via the
/// smooth exponential (`xi -> 0`) limit.
pub const XI_EXP_EPS: f64 = 1e-7;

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
