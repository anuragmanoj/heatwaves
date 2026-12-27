#!/usr/bin/env python3
"""Reproducible pure-Python baseline vs release Rust CLI benchmark and parity check.

Uses only the Python standard library so numerical parity (<= tol) and wall-clock
speedup (< 0.25x of pure Python on 50,000 daily rows) can be verified cleanly on
any machine without external packages.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MONTH_OFFSET_LEAP = (0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335)
EPOCH_ORDINAL = datetime.date(1970, 1, 1).toordinal()
XI_EXP_EPS = 1e-7
MIN_XI = -0.99
SUPPORT_EPS = 1e-12


def date_to_days_str(raw: str) -> tuple[int, int, int]:
    y = int(raw[0:4])
    m = int(raw[5:7])
    d = int(raw[8:10])
    days = datetime.date(y, m, d).toordinal() - EPOCH_ORDINAL
    cal_day = MONTH_OFFSET_LEAP[m - 1] + (d - 1)
    return days, y, cal_day


def days_to_iso(days: int) -> str:
    return datetime.date.fromordinal(EPOCH_ORDINAL + days).isoformat()


def quantile_type7_sorted(sorted_vals: list[float], p: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("quantile requires at least one finite value")
    if n == 1:
        return sorted_vals[0]
    h = p * (n - 1)
    lo = math.floor(h)
    hi = math.ceil(h)
    frac = h - lo
    v_lo = sorted_vals[lo]
    v_hi = sorted_vals[hi]
    if frac == 0.0 or v_lo == v_hi:
        return v_lo
    if frac == 1.0:
        return v_hi
    if (v_lo < 0.0) != (v_hi < 0.0):
        return (1.0 - frac) * v_lo + frac * v_hi
    return v_lo + frac * (v_hi - v_lo)


def quantile_type7(values: list[float], p: float) -> float:
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        raise ValueError("quantile requires at least one finite value")
    clean.sort()
    return quantile_type7_sorted(clean, p)


def median_exact(values: list[float]) -> float:
    if not values:
        raise ValueError("median requires at least one finite value")
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def gpd_log_likelihood(exceedances: list[float], sigma: float, xi: float) -> float | None:
    if not exceedances or not math.isfinite(sigma) or sigma <= 0.0 or not math.isfinite(xi) or xi <= MIN_XI:
        return None
    inv_sigma = 1.0 / sigma
    max_z = 0.0
    for y in exceedances:
        z = y * inv_sigma
        if 1.0 + xi * z <= SUPPORT_EPS:
            return None
        if z > max_z:
            max_z = z

    k = float(len(exceedances))
    if xi == 0.0:
        total = sum(exceedances) * inv_sigma
        ll = -k * math.log(sigma) - total
    elif abs(xi) < XI_EXP_EPS and abs(xi * max_z) < 1e-4:
        total = 0.0
        for y in exceedances:
            z = y * inv_sigma
            xz = xi * z
            total += z + xz - 0.5 * (xz * z)
        ll = -k * math.log(sigma) - total
    else:
        total_log = 0.0
        xi_over_sigma = xi * inv_sigma
        for y in exceedances:
            total_log += math.log1p(xi_over_sigma * y)
        ll = -k * math.log(sigma) - (1.0 + 1.0 / xi) * total_log
    return ll if math.isfinite(ll) else None


def nelder_mead_2d(
    initial: tuple[float, float],
    steps: tuple[float, float],
    objective,
    max_iter: int = 500,
    f_tol: float = 1e-12,
    x_tol: float = 1e-10,
) -> tuple[list[float], float, bool]:
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5

    def eval_fn(pt: list[float]) -> float:
        v = objective(pt)
        return math.inf if math.isnan(v) else v

    v0 = [initial[0], initial[1]]
    v1 = [initial[0] + steps[0], initial[1]]
    v2 = [initial[0], initial[1] + steps[1]]
    simplex = [[v0, eval_fn(v0)], [v1, eval_fn(v1)], [v2, eval_fn(v2)]]

    converged = False
    for _ in range(max_iter):
        simplex.sort(key=lambda item: item[1])
        best_val = simplex[0][1]
        worst_val = simplex[2][1]
        if math.isfinite(best_val) and math.isfinite(worst_val):
            f_spread = abs(worst_val - best_val)
            x_spread = max(
                abs(simplex[1][0][0] - simplex[0][0][0]),
                abs(simplex[1][0][1] - simplex[0][0][1]),
                abs(simplex[2][0][0] - simplex[0][0][0]),
                abs(simplex[2][0][1] - simplex[0][0][1]),
            )
            if f_spread <= f_tol and x_spread <= x_tol:
                converged = True
                break

        c0 = 0.5 * (simplex[0][0][0] + simplex[1][0][0])
        c1 = 0.5 * (simplex[0][0][1] + simplex[1][0][1])
        w0, w1 = simplex[2][0]

        r = [c0 + alpha * (c0 - w0), c1 + alpha * (c1 - w1)]
        f_r = eval_fn(r)

        if f_r < simplex[0][1]:
            e = [c0 + gamma * (r[0] - c0), c1 + gamma * (r[1] - c1)]
            f_e = eval_fn(e)
            simplex[2] = [e, f_e] if f_e < f_r else [r, f_r]
        elif f_r < simplex[1][1]:
            simplex[2] = [r, f_r]
        else:
            accepted = False
            if f_r < simplex[2][1]:
                ct = [c0 + rho * (r[0] - c0), c1 + rho * (r[1] - c1)]
                f_c = eval_fn(ct)
                if f_c <= f_r:
                    simplex[2] = [ct, f_c]
                    accepted = True
            else:
                ct = [c0 + rho * (w0 - c0), c1 + rho * (w1 - c1)]
                f_c = eval_fn(ct)
                if f_c < simplex[2][1]:
                    simplex[2] = [ct, f_c]
                    accepted = True
            if not accepted:
                b0, b1 = simplex[0][0]
                for idx in (1, 2):
                    nx = [b0 + sigma * (simplex[idx][0][0] - b0), b1 + sigma * (simplex[idx][0][1] - b1)]
                    simplex[idx] = [nx, eval_fn(nx)]

    simplex.sort(key=lambda item: item[1])
    if not converged and math.isfinite(simplex[0][1]) and math.isfinite(simplex[2][1]):
        f_spread = abs(simplex[2][1] - simplex[0][1])
        x_spread = max(
            abs(simplex[1][0][0] - simplex[0][0][0]),
            abs(simplex[1][0][1] - simplex[0][0][1]),
            abs(simplex[2][0][0] - simplex[0][0][0]),
            abs(simplex[2][0][1] - simplex[0][0][1]),
        )
        if f_spread <= f_tol and x_spread <= x_tol:
            converged = True
    return simplex[0][0], simplex[0][1], converged


def fit_pot_gpd_py(values: list[float], threshold: float) -> dict:
    exceedances = [v - threshold for v in values if math.isfinite(v) and v > threshold]
    k = len(exceedances)
    if k < 10:
        raise RuntimeError(f"Insufficient exceedances: {k}")

    mean_y = sum(exceedances) / k
    var_y = sum((y - mean_y) ** 2 for y in exceedances) / (k - 1)
    if not math.isfinite(var_y) or var_y <= 0.0:
        raise ValueError("degenerate zero-variance exceedances cannot be fit to GPD")
    max_y = max(exceedances)
    ratio = (mean_y * mean_y) / var_y
    xi0 = max(-0.45, min(2.0, 0.5 * (1.0 - ratio)))
    sigma0 = 0.5 * mean_y * (1.0 + ratio)
    if not math.isfinite(sigma0) or sigma0 <= 0.0:
        sigma0 = mean_y
    if xi0 < 0.0:
        min_sigma = (-xi0 * max_y) * 1.15 + 1e-9
        if sigma0 < min_sigma:
            sigma0 = min_sigma
    if gpd_log_likelihood(exceedances, sigma0, xi0) is None:
        sigma0, xi0 = mean_y, 0.0

    exp_ll = gpd_log_likelihood(exceedances, mean_y, 0.0)
    if exp_ll is None:
        raise RuntimeError("exponential baseline log-likelihood is non-finite")

    def obj(pt: list[float]) -> float:
        log_s, xi = pt[0], pt[1]
        if not math.isfinite(log_s) or not math.isfinite(xi) or abs(log_s) > 300.0:
            return math.inf
        ll = gpd_log_likelihood(exceedances, math.exp(log_s), xi)
        return -ll if ll is not None else math.inf

    params, val, conv = nelder_mead_2d((math.log(sigma0), xi0), (0.1, 0.1), obj)
    if (not conv) or (-val < exp_ll - 1e-9):
        p2, v2, c2 = nelder_mead_2d((math.log(mean_y), 0.0), (0.1, 0.1), obj)
        if c2 and ((not conv) or v2 < val):
            params, val, conv = p2, v2, c2
    if not conv:
        raise RuntimeError("Nelder-Mead did not converge within iteration budget")

    sigma = math.exp(params[0])
    xi = params[1]
    ll = gpd_log_likelihood(exceedances, sigma, xi)
    if ll is None:
        raise RuntimeError("fitted GPD parameters violate support condition")
    if abs(xi) < 1e-6 and exp_ll >= ll:
        xi, sigma, ll = 0.0, mean_y, exp_ll
    if ll < exp_ll - 1e-9:
        raise RuntimeError("fitted log-likelihood is below exponential baseline")

    return {
        "threshold": threshold,
        "n_exceedances": k,
        "xi": xi,
        "sigma": sigma,
        "log_likelihood": ll,
    }


def mann_kendall_theil_sen_xy_py(times: list[float], values: list[float]) -> dict:
    if len(times) != len(values):
        raise ValueError(f"length mismatch: times={len(times)}, values={len(values)}")
    n = len(values)
    if n < 3:
        raise ValueError(f"Mann-Kendall/Theil-Sen requires at least 3 points, got {n}")
    for i in range(1, n):
        if times[i] <= times[i - 1]:
            raise ValueError(f"times must be strictly increasing at index {i}")
    s = 0
    for i in range(n):
        xi = values[i]
        for j in range(i + 1, n):
            xj = values[j]
            if xj > xi:
                s += 1
            elif xj < xi:
                s -= 1

    sv = sorted(values)
    tie_term = 0
    run_len = 1
    for i in range(1, n):
        if sv[i] == sv[i - 1]:
            run_len += 1
        else:
            if run_len > 1:
                tie_term += run_len * (run_len - 1) * (2 * run_len + 5)
            run_len = 1
    if run_len > 1:
        tie_term += run_len * (run_len - 1) * (2 * run_len + 5)

    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    if var_s <= 0.0:
        raise ValueError("all-tied series has zero Mann-Kendall variance")
    tau = s / (0.5 * n * (n - 1))
    if s > 0:
        z = (s - 1) / math.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / math.sqrt(var_s)
    else:
        z = 0.0
    p_value = max(0.0, min(1.0, math.erfc(abs(z) / math.sqrt(2.0))))

    slopes = []
    for i in range(n):
        ti, xi = times[i], values[i]
        for j in range(i + 1, n):
            slopes.append((values[j] - xi) / (times[j] - ti))
    sen_slope = median_exact(slopes)
    intercept = median_exact([values[i] - sen_slope * times[i] for i in range(n)])

    return {
        "series": "annual_max_t_max",
        "n_years": n,
        "tau": tau,
        "s_stat": float(s),
        "p_value": p_value,
        "sen_slope": sen_slope,
        "intercept": intercept,
    }


def run_python_pipeline(
    csv_path: Path,
    json_out_path: Path,
    baseline_start_str: str,
    baseline_end_str: str,
    window_half_width: int = 15,
    gpd_quantile: float = 0.95,
) -> dict:
    base_start, _, _ = date_to_days_str(baseline_start_str)
    base_end, _, _ = date_to_days_str(baseline_end_str)

    dates: list[int] = []
    years: list[int] = []
    cal_days: list[int] = []
    t_max: list[float] = []
    t_min: list[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        di = header.index("date")
        hi_i = header.index("t_max")
        lo_i = header.index("t_min")
        for row in reader:
            if not row:
                continue
            d, y, cd = date_to_days_str(row[di].strip())
            s_hi = row[hi_i].strip()
            s_lo = row[lo_i].strip()
            v_hi = math.nan if s_hi in ("", "NaN", "NA", "nan", "null") else float(s_hi)
            v_lo = math.nan if s_lo in ("", "NaN", "NA", "nan", "null") else float(s_lo)
            dates.append(d)
            years.append(y)
            cal_days.append(cd)
            t_max.append(v_hi)
            t_min.append(v_lo)

    n = len(dates)
    daily_mean = [
        0.5 * (t_max[i] + t_min[i]) if (math.isfinite(t_max[i]) and math.isfinite(t_min[i])) else math.nan
        for i in range(n)
    ]

    base_means = [
        daily_mean[i]
        for i in range(n)
        if base_start <= dates[i] <= base_end and math.isfinite(daily_mean[i])
    ]
    t_95 = quantile_type7(base_means, 0.95)

    # NaN-masked compensated prefix sum (contiguous synthetic daily series).
    p_sum = [0.0] * (n + 1)
    p_comp = [0.0] * (n + 1)
    p_nan = [0] * (n + 1)
    for i in range(n):
        x = daily_mean[i]
        if math.isfinite(x):
            sp = p_sum[i]
            t = sp + x
            delta = (sp - t) + x if abs(sp) >= abs(x) else (x - t) + sp
            p_sum[i + 1] = t
            p_comp[i + 1] = p_comp[i] + delta
            p_nan[i + 1] = p_nan[i]
        else:
            p_sum[i + 1] = p_sum[i]
            p_comp[i + 1] = p_comp[i]
            p_nan[i + 1] = p_nan[i] + 1

    ehf = [math.nan] * n
    max_ehf = 0.0
    sum_positive_ehf = 0.0
    for i in range(30, n):
        if p_nan[i + 1] == p_nan[i - 2] and p_nan[i] == p_nan[i - 30]:
            dmi3 = ((p_sum[i + 1] - p_sum[i - 2]) + (p_comp[i + 1] - p_comp[i - 2])) / 3.0
            dmi30 = ((p_sum[i] - p_sum[i - 30]) + (p_comp[i] - p_comp[i - 30])) / 30.0
            sig = dmi3 - t_95
            accl = dmi3 - dmi30
            val = sig * (accl if accl > 1.0 else 1.0)
            ehf[i] = val
            if val > 0.0:
                if val > max_ehf:
                    max_ehf = val
                sum_positive_ehf += val

    # HWMI calendar-window T_90(d) and annual maxima IQR.
    buckets: list[list[float]] = [[] for _ in range(366)]
    base_annual_max: dict[int, float] = {}
    all_annual_max: dict[int, float] = {}
    for i in range(n):
        hi = t_max[i]
        if math.isfinite(hi):
            y = years[i]
            prev_all = all_annual_max.get(y)
            if prev_all is None or hi > prev_all:
                all_annual_max[y] = hi
            if base_start <= dates[i] <= base_end:
                buckets[cal_days[i]].append(hi)
                prev_b = base_annual_max.get(y)
                if prev_b is None or hi > prev_b:
                    base_annual_max[y] = hi

    t_90_by_day = [math.nan] * 366
    span = 2 * window_half_width + 1
    for cd in range(366):
        wvals: list[float] = []
        for off in range(span):
            wvals.extend(buckets[(cd + 366 - window_half_width + off) % 366])
        if wvals:
            wvals.sort()
            t_90_by_day[cd] = quantile_type7_sorted(wvals, 0.90)

    base_ann_sorted = sorted(base_annual_max.values())
    t_25_ref = quantile_type7_sorted(base_ann_sorted, 0.25)
    t_75_ref = quantile_type7_sorted(base_ann_sorted, 0.75)
    iqr = t_75_ref - t_25_ref

    daily_mag = [0.0] * n
    max_daily_mag = 0.0
    for i in range(n):
        hi = t_max[i]
        if not math.isfinite(hi):
            daily_mag[i] = math.nan
        elif hi > t_25_ref:
            m = (hi - t_25_ref) / iqr
            daily_mag[i] = m
            if m > max_daily_mag:
                max_daily_mag = m

    # EHF >= 3-day events.
    events = []
    run_start: int | None = None
    for i in range(n):
        active = math.isfinite(ehf[i]) and ehf[i] > 0.0
        if not active:
            if run_start is not None:
                if i - run_start >= 3:
                    ev_slice = ehf[run_start:i]
                    events.append(
                        {
                            "start_date": days_to_iso(dates[run_start]),
                            "end_date": days_to_iso(dates[i - 1]),
                            "start_idx": run_start,
                            "end_idx": i - 1,
                            "duration": i - run_start,
                            "peak_ehf": max(ev_slice),
                            "cumulative_ehf": sum(ev_slice),
                            "hwmi": sum(daily_mag[k] for k in range(run_start, i) if math.isfinite(daily_mag[k])),
                        }
                    )
                run_start = None
        elif run_start is None:
            run_start = i
    if run_start is not None and n - run_start >= 3:
        ev_slice = ehf[run_start:n]
        events.append(
            {
                "start_date": days_to_iso(dates[run_start]),
                "end_date": days_to_iso(dates[n - 1]),
                "start_idx": run_start,
                "end_idx": n - 1,
                "duration": n - run_start,
                "peak_ehf": max(ev_slice),
                "cumulative_ehf": sum(ev_slice),
                "hwmi": sum(daily_mag[k] for k in range(run_start, n) if math.isfinite(daily_mag[k])),
            }
        )

    # HWMI >= 3-day T_max > T_90(d) events.
    hwmi_mags: list[float] = []
    run_start = None
    for i in range(n):
        hi = t_max[i]
        t90 = t_90_by_day[cal_days[i]]
        active = math.isfinite(hi) and math.isfinite(t90) and hi > t90
        if not active:
            if run_start is not None:
                if i - run_start >= 3:
                    hwmi_mags.append(sum(daily_mag[run_start:i]))
                run_start = None
        elif run_start is None:
            run_start = i
    if run_start is not None and n - run_start >= 3:
        hwmi_mags.append(sum(daily_mag[run_start:n]))

    gpd_threshold = quantile_type7(t_max, gpd_quantile)
    gpd = fit_pot_gpd_py(t_max, gpd_threshold)
    gpd["quantile"] = gpd_quantile

    sorted_years = sorted(all_annual_max.keys())
    trend = mann_kendall_theil_sen_xy_py(
        [float(y) for y in sorted_years],
        [all_annual_max[y] for y in sorted_years],
    )

    report = {
        "rows": n,
        "baseline": {
            "start_date": baseline_start_str,
            "end_date": baseline_end_str,
            "window_half_width": window_half_width,
        },
        "ehf": {
            "t_95": t_95,
            "event_count": len(events),
            "total_heatwave_days": sum(e["duration"] for e in events),
            "max_duration": max((e["duration"] for e in events), default=0),
            "max_ehf": max_ehf,
            "sum_positive_ehf": sum_positive_ehf,
            "events": events,
        },
        "hwmi": {
            "t_25_ref": t_25_ref,
            "t_75_ref": t_75_ref,
            "event_count": len(hwmi_mags),
            "peak_hwmi": max(hwmi_mags, default=0.0),
            "total_hwmi": sum(hwmi_mags),
            "max_daily_magnitude": max_daily_mag,
        },
        "gpd": gpd,
        "trend": trend,
    }

    json_out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def generate_synthetic_csv(csv_path: Path, rows: int, seed: int) -> tuple[str, str]:
    rng = random.Random(seed)
    start_date = datetime.date(1890, 1, 1)
    anom = 0.0
    heat_rem = 0
    heat_amp = 0.0

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("date,t_max,t_min\n")
        for i in range(rows):
            dt = start_date + datetime.timedelta(days=i)
            doy = dt.timetuple().tm_yday
            year_offset = dt.year - 1890

            # ~0.4% missing days outside the first 35 days so warmup stays clean.
            if i >= 35 and rng.random() < 0.004:
                f.write(f"{dt.isoformat()},NaN,NaN\n")
                anom *= 0.5
                continue

            seasonal = 19.0 + 11.5 * math.sin(2.0 * math.pi * (doy - 105.0) / 365.25)
            warming = 0.016 * year_offset
            anom = 0.62 * anom + rng.gauss(0.0, 2.1)

            if heat_rem > 0:
                boost = heat_amp
                heat_rem -= 1
            elif dt.month in (6, 7, 8) and rng.random() < 0.014:
                heat_rem = rng.randint(3, 6)
                heat_amp = rng.uniform(5.5, 9.5)
                boost = heat_amp
            else:
                boost = 0.0

            hi = seasonal + warming + anom + boost
            spread = 7.5 + rng.uniform(0.0, 3.5)
            lo = hi - spread
            f.write(f"{dt.isoformat()},{hi:.4f},{lo:.4f}\n")

    end_date = start_date + datetime.timedelta(days=rows - 1)
    base_end = min(datetime.date(1919, 12, 31), end_date)
    return start_date.isoformat(), base_end.isoformat()


def compare_reports(py_rep: dict, rs_rep: dict, tol: float) -> dict:
    int_checks = [
        ("rows", py_rep["rows"], rs_rep["rows"]),
        ("ehf.event_count", py_rep["ehf"]["event_count"], rs_rep["ehf"]["event_count"]),
        ("ehf.total_heatwave_days", py_rep["ehf"]["total_heatwave_days"], rs_rep["ehf"]["total_heatwave_days"]),
        ("ehf.max_duration", py_rep["ehf"]["max_duration"], rs_rep["ehf"]["max_duration"]),
        ("hwmi.event_count", py_rep["hwmi"]["event_count"], rs_rep["hwmi"]["event_count"]),
        ("gpd.n_exceedances", py_rep["gpd"]["n_exceedances"], rs_rep["gpd"]["n_exceedances"]),
        ("trend.n_years", py_rep["trend"]["n_years"], rs_rep["trend"]["n_years"]),
    ]
    for name, a, b in int_checks:
        if a != b:
            raise AssertionError(f"Exact count mismatch for {name}: python={a}, rust={b}")

    diffs: dict[str, float] = {
        "ehf.t_95": abs(py_rep["ehf"]["t_95"] - rs_rep["ehf"]["t_95"]),
        "ehf.max_ehf": abs(py_rep["ehf"]["max_ehf"] - rs_rep["ehf"]["max_ehf"]),
        "ehf.sum_positive_ehf": abs(py_rep["ehf"]["sum_positive_ehf"] - rs_rep["ehf"]["sum_positive_ehf"]),
        "hwmi.t_25_ref": abs(py_rep["hwmi"]["t_25_ref"] - rs_rep["hwmi"]["t_25_ref"]),
        "hwmi.t_75_ref": abs(py_rep["hwmi"]["t_75_ref"] - rs_rep["hwmi"]["t_75_ref"]),
        "hwmi.peak_hwmi": abs(py_rep["hwmi"]["peak_hwmi"] - rs_rep["hwmi"]["peak_hwmi"]),
        "hwmi.total_hwmi": abs(py_rep["hwmi"]["total_hwmi"] - rs_rep["hwmi"]["total_hwmi"]),
        "hwmi.max_daily_magnitude": abs(
            py_rep["hwmi"]["max_daily_magnitude"] - rs_rep["hwmi"]["max_daily_magnitude"]
        ),
        "gpd.threshold": abs(py_rep["gpd"]["threshold"] - rs_rep["gpd"]["threshold"]),
        "gpd.xi": abs(py_rep["gpd"]["xi"] - rs_rep["gpd"]["xi"]),
        "gpd.sigma": abs(py_rep["gpd"]["sigma"] - rs_rep["gpd"]["sigma"]),
        "gpd.log_likelihood": abs(py_rep["gpd"]["log_likelihood"] - rs_rep["gpd"]["log_likelihood"]),
        "trend.s_stat": abs(py_rep["trend"]["s_stat"] - rs_rep["trend"]["s_stat"]),
        "trend.tau": abs(py_rep["trend"]["tau"] - rs_rep["trend"]["tau"]),
        "trend.p_value": abs(py_rep["trend"]["p_value"] - rs_rep["trend"]["p_value"]),
        "trend.sen_slope": abs(py_rep["trend"]["sen_slope"] - rs_rep["trend"]["sen_slope"]),
        "trend.intercept": abs(py_rep["trend"]["intercept"] - rs_rep["trend"]["intercept"]),
    }

    max_ev_peak = 0.0
    max_ev_cum = 0.0
    max_ev_hwmi = 0.0
    for pe, re_ev in zip(py_rep["ehf"]["events"], rs_rep["ehf"]["events"]):
        if (
            pe["start_idx"] != re_ev["start_idx"]
            or pe["end_idx"] != re_ev["end_idx"]
            or pe["start_date"] != re_ev["start_date"]
            or pe["end_date"] != re_ev["end_date"]
        ):
            raise AssertionError(f"Event alignment mismatch: python={pe}, rust={re_ev}")
        max_ev_peak = max(max_ev_peak, abs(pe["peak_ehf"] - re_ev["peak_ehf"]))
        max_ev_cum = max(max_ev_cum, abs(pe["cumulative_ehf"] - re_ev["cumulative_ehf"]))
        max_ev_hwmi = max(max_ev_hwmi, abs(pe["hwmi"] - re_ev["hwmi"]))

    diffs["ehf.events.peak_ehf"] = max_ev_peak
    diffs["ehf.events.cumulative_ehf"] = max_ev_cum
    diffs["ehf.events.hwmi"] = max_ev_hwmi

    worst_key = max(diffs, key=lambda k: diffs[k])
    worst_val = diffs[worst_key]
    if worst_val > tol:
        raise AssertionError(f"Numerical parity failed on {worst_key}: diff={worst_val:.3e} > tol={tol:.3e}")

    return {"max_abs_diff": worst_val, "worst_metric": worst_key, "diffs": diffs}


def format_markdown_report(summary: dict) -> str:
    d = summary["parity"]["diffs"]
    return "\n".join(
        [
            "# Benchmark & Parity Verification Results",
            "",
            f"- **Rows:** `{summary['rows']:,}` daily observations ({summary['baseline_start']} to {summary['baseline_end']} baseline)",
            f"- **Release Build:** `{summary['release_build_seconds']:.3f}s`",
            f"- **Pure Python (median of {summary['trials']}):** `{summary['python_median_ms']:.2f} ms`",
            f"- **Rust CLI Subprocess (median of {summary['trials']}):** `{summary['rust_median_ms']:.2f} ms`",
            f"- **Runtime Ratio (Rust / Python):** `{summary['runtime_ratio']:.4f}x` (`{summary['speedup_x']:.1f}x` faster; contract `< 0.25x`)",
            f"- **Max Absolute Diff:** `{summary['parity']['max_abs_diff']:.3e}` on `{summary['parity']['worst_metric']}` (contract `<= {summary['tol']:.0e}`)",
            "",
            "| Metric | Pure Python | Rust CLI | Abs Diff |",
            "| :--- | ---: | ---: | ---: |",
            f"| EHF `t_95` | `{summary['metrics']['ehf']['t_95']:.8f}` | `{summary['rust_metrics']['ehf']['t_95']:.8f}` | `{d['ehf.t_95']:.2e}` |",
            f"| EHF `max_ehf` | `{summary['metrics']['ehf']['max_ehf']:.8f}` | `{summary['rust_metrics']['ehf']['max_ehf']:.8f}` | `{d['ehf.max_ehf']:.2e}` |",
            f"| EHF `sum_positive_ehf` | `{summary['metrics']['ehf']['sum_positive_ehf']:.6f}` | `{summary['rust_metrics']['ehf']['sum_positive_ehf']:.6f}` | `{d['ehf.sum_positive_ehf']:.2e}` |",
            f"| HWMI `peak_hwmi` | `{summary['metrics']['hwmi']['peak_hwmi']:.8f}` | `{summary['rust_metrics']['hwmi']['peak_hwmi']:.8f}` | `{d['hwmi.peak_hwmi']:.2e}` |",
            f"| HWMI `total_hwmi` | `{summary['metrics']['hwmi']['total_hwmi']:.6f}` | `{summary['rust_metrics']['hwmi']['total_hwmi']:.6f}` | `{d['hwmi.total_hwmi']:.2e}` |",
            f"| GPD `xi` | `{summary['metrics']['gpd']['xi']:.8f}` | `{summary['rust_metrics']['gpd']['xi']:.8f}` | `{d['gpd.xi']:.2e}` |",
            f"| GPD `sigma` | `{summary['metrics']['gpd']['sigma']:.8f}` | `{summary['rust_metrics']['gpd']['sigma']:.8f}` | `{d['gpd.sigma']:.2e}` |",
            f"| MK `S` | `{summary['metrics']['trend']['s_stat']:.1f}` | `{summary['rust_metrics']['trend']['s_stat']:.1f}` | `{d['trend.s_stat']:.2e}` |",
            f"| MK `p_value` | `{summary['metrics']['trend']['p_value']:.8e}` | `{summary['rust_metrics']['trend']['p_value']:.8e}` | `{d['trend.p_value']:.2e}` |",
            f"| Theil-Sen `sen_slope` | `{summary['metrics']['trend']['sen_slope']:.8f}` | `{summary['rust_metrics']['trend']['sen_slope']:.8f}` | `{d['trend.sen_slope']:.2e}` |",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark and verify heatwaves Rust CLI vs pure Python")
    parser.add_argument("--rows", type=int, default=50000, help="Number of daily rows to generate")
    parser.add_argument("--tol", type=float, default=1e-6, help="Maximum allowed absolute numerical diff")
    parser.add_argument("--seed", type=int, default=20260401, help="Deterministic RNG seed")
    parser.add_argument("--trials", type=int, default=3, help="Number of timed trials per implementation")
    parser.add_argument("--rebuild", action="store_true", help="Force cargo build --release before benchmarking")
    parser.add_argument("--write-results", action="store_true", help="Write measured results under benchmarks/results/")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    bin_path = repo_root / "target" / "release" / ("heatwaves.exe" if sys.platform == "win32" else "heatwaves")

    build_start = time.perf_counter()
    if args.rebuild or not bin_path.exists():
        subprocess.run(["cargo", "build", "--release"], cwd=repo_root, check=True)
    build_seconds = time.perf_counter() - build_start

    with tempfile.TemporaryDirectory(prefix="heatwaves-bench-") as tmp:
        tmp_dir = Path(tmp)
        csv_path = tmp_dir / "daily.csv"
        py_json = tmp_dir / "py.json"
        rs_json = tmp_dir / "rs.json"

        base_start, base_end = generate_synthetic_csv(csv_path, args.rows, args.seed)

        py_times: list[float] = []
        py_rep: dict = {}
        for _ in range(args.trials):
            t0 = time.perf_counter()
            py_rep = run_python_pipeline(csv_path, py_json, base_start, base_end)
            py_times.append(time.perf_counter() - t0)

        rs_cmd = [
            str(bin_path),
            "analyze",
            "--input",
            str(csv_path),
            "--out",
            str(rs_json),
            "--baseline-start",
            base_start,
            "--baseline-end",
            base_end,
            "--gpd-quantile",
            "0.95",
        ]
        rs_times: list[float] = []
        for _ in range(args.trials):
            t0 = time.perf_counter()
            subprocess.run(rs_cmd, check=True)
            rs_times.append(time.perf_counter() - t0)

        rs_rep = json.loads(rs_json.read_text(encoding="utf-8"))

    parity = compare_reports(py_rep, rs_rep, args.tol)
    py_med = statistics.median(py_times)
    rs_med = statistics.median(rs_times)
    ratio = rs_med / py_med
    speedup = py_med / rs_med

    if args.rows >= 10000 and ratio >= 0.25:
        raise AssertionError(
            f"Speed gate failed: Rust/Python ratio={ratio:.4f}x >= 0.25x "
            f"(rust={rs_med * 1000:.2f}ms, python={py_med * 1000:.2f}ms)"
        )

    def slim_metrics(rep: dict) -> dict:
        return {
            "ehf": {k: v for k, v in rep["ehf"].items() if k != "events"},
            "hwmi": rep["hwmi"],
            "gpd": rep["gpd"],
            "trend": rep["trend"],
        }

    summary = {
        "rows": args.rows,
        "seed": args.seed,
        "trials": args.trials,
        "tol": args.tol,
        "baseline_start": base_start,
        "baseline_end": base_end,
        "release_build_seconds": round(build_seconds, 4),
        "python_median_ms": round(py_med * 1000.0, 3),
        "rust_median_ms": round(rs_med * 1000.0, 3),
        "runtime_ratio": round(ratio, 5),
        "speedup_x": round(speedup, 2),
        "parity": parity,
        "metrics": slim_metrics(py_rep),
        "rust_metrics": slim_metrics(rs_rep),
    }

    if args.write_results:
        res_dir = repo_root / "benchmarks" / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "latest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (res_dir / "latest.md").write_text(format_markdown_report(summary), encoding="utf-8")

    print(
        f"PASS rows={args.rows} py={summary['python_median_ms']:.2f}ms "
        f"rust={summary['rust_median_ms']:.2f}ms ratio={ratio:.4f}x ({speedup:.1f}x faster) "
        f"max_diff={parity['max_abs_diff']:.3e} ({parity['worst_metric']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
