# Architecture Decisions

## ADR-001: Zero-Dependency Rust 2021 Core
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Implement all climate indices, extreme value fitting, trend tests, CSV/JSON codecs, and CLI parsing using only the Rust 2021 standard library (`[dependencies]` empty) with `#![forbid(unsafe_code)]`.
- **Rationale:** Guarantees deterministic builds, fast release compile times (< 3s), zero transitive supply-chain surface, and memory safety enforced by the compiler.
- **Alternatives considered:** Adding `serde`, `csv`, `statrs`, or `clap` (rejected to preserve a pure-stdlib zero-dependency core).

## ADR-002: Proleptic Gregorian Day Indexing & NaN-Safe Prefix Sums
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Represent dates as proleptic Gregorian days since Unix epoch (`1970-01-01 = 0`) using Howard Hinnant civil calendar conversions, enforce strict monotonicity and `t_max >= t_min` on finite pairs, and compute EHF `DMI_3`/`DMI_30` with NaN-masked compensated prefix sums on contiguous calendar days.
- **Rationale:** Integer day indices keep windowing exact and O(1) across leap years, compensated prefix sums avoid cancellation drift over multi-century records, and NaN masking prevents a single missing day from poisoning subsequent rolling windows while strictly breaking heatwave streaks.
- **Alternatives considered:** Naive rolling sums (rejected due to floating-point drift and NaN propagation) and external datetime crates (rejected per ADR-001).

## ADR-003: Hyndman-Fan Type-7 Quantiles & 366-Day Calendar Windowing
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Use Hyndman-Fan Type-7 linear interpolation for all empirical quantiles, 366-slot circular calendar bucketing with configurable half-width (default 15 -> 31-day centered window) for HWMI `T_90(d)`, and Russo et al. (2015) HWMId interquartile scaling (`T_25_ref`, `T_75_ref`) computed over per-year baseline annual maximum `t_max` with a `DegenerateSpread` guard when `T_75_ref == T_25_ref`.
- **Rationale:** Type-7 matches standard NumPy/R defaults for reproducible cross-language parity, circular 366-day bucketing handles leap days and year boundaries cleanly in O(Y log Y) preprocessing plus O(N) lookup, and per-year annual maxima match Russo et al. (2015) HWMId while rejecting degenerate single-year or flat-maximum baselines.
- **Alternatives considered:** Per-day rescanning of the full baseline (rejected as O(N * B)) and pooled daily `t_max` quartiles (rejected because pooled seasonal daily distributions understate extreme-event HWMId scaling relative to annual maxima).

## ADR-004: POT GPD MLE via Log-Scale Nelder-Mead with Exponential Limit
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Initialize Generalized Pareto MLE from Hosking-Wallis Method-of-Moments `(sigma_0, xi_0)`, optimize in `(ln(sigma), xi)` using Nelder-Mead with `xi > -0.99` and strict `1 + xi * y_j / sigma > 0` support enforcement, and evaluate `|xi| < 1e-7` via the smooth exponential limit.
- **Rationale:** Log-scale parameterization preserves `sigma > 0` and keeps simplex geometry scale-invariant, the `xi > -0.99` support guard prevents unbounded likelihood spikes, and the `xi -> 0` expansion eliminates `1/xi` cancellation near the exponential distribution.
- **Alternatives considered:** Newton-Raphson Hessian inversion (rejected because GPD Hessians can become indefinite near the support boundary) and L-moments only (rejected because MLE is required by the specification).

## ADR-005: Tie-Corrected Mann-Kendall & Quickselect Theil-Sen Estimator
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Compute exact Mann-Kendall `S` and tie-corrected `Var(S)` using wide integer accumulators, evaluate two-sided normal p-values with a pure-Rust Kummer/Lentz `erfc`, and compute Theil-Sen median slope via `select_nth_unstable_by` in O(N^2) time with Hodges-Lehmann intercept `median(x_i - slope * t_i)`.
- **Rationale:** Wide accumulators prevent variance overflow, pure-Rust `erfc` matches IEEE `math.erfc` to ~1e-15 without `libm`, and running trend analysis on annual maxima keeps multi-century daily pipelines in sub-millisecond territory.
- **Alternatives considered:** Full sort of pairwise slopes (O(N^2 log N) vs O(N^2) quickselect) and asymptotic approximations without tie correction (rejected for inaccurate p-values on rounded temperature series).

## ADR-006: Zero-Dep CLI, RFC-8259 JSON Output & 50k Cross-Language Parity Harness
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Expose `heatwaves analyze --input <csv> --out <json>` using zero-dependency argument parsing and RFC-8259 JSON formatting, and verify end-to-end numerical parity (`<= 1e-6`) and subprocess wall-clock speedup (`< 0.25x`) against a pure-Python standard-library baseline on 50,000 daily rows in `benchmarks/bench.py`.
- **Rationale:** Testing the compiled CLI subprocess against an independent Python implementation over identical disk CSV inputs validates I/O, calendar indexing, EHF, HWMId, POT GPD MLE, and annual-maxima trend analysis across the real user boundary without third-party dependencies.
- **Alternatives considered:** Microbenchmarking internal functions via FFI (rejected because it omits CSV parsing and JSON serialization overhead measured at the CLI boundary).
