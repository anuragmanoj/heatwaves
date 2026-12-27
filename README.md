# heatwaves

Zero-dependency Rust 2021 (`#![forbid(unsafe_code)]`) library and CLI for heatwave detection, magnitude scoring, extreme-value modeling, and monotonic trend analysis.

## Scope

- **Excess Heat Factor (EHF):** Nairn & Fawcett (2013/2015) `DMI_3` / `DMI_30` rolling kernels and >= 3-day streak detection.
- **Heat Wave Magnitude Index (HWMI):** Russo et al. (2014) 31-day centered calendar `T_90(d)` thresholds and interquartile magnitude accumulation.
- **Peaks-Over-Threshold GPD MLE:** Method-of-Moments initialized Nelder-Mead optimization with `xi -> 0` exponential limit.
- **Trend Detection:** Tie-corrected Mann-Kendall test (`S`, `tau`, two-sided `p`) and Theil-Sen median slope/intercept.
- **CLI & I/O:** Streaming CSV reader/writer and deterministic JSON output with zero external dependencies.

## Verification

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release
python3 benchmarks/bench.py --rows 50000 --tol 1e-6
```
