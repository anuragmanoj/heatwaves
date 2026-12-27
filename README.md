# heatwaves

Zero-dependency Rust 2021 (`#![forbid(unsafe_code)]`) library and CLI for heatwave detection, magnitude scoring, extreme-value modeling, and monotonic trend analysis.

## Architecture

| Module | Responsibility |
| :--- | :--- |
| `src/lib.rs` | `#![forbid(unsafe_code)]` crate root, `DailySeries`, `BaselineWindow`, `HeatwaveEvent`, `GpdFit`, `TrendResult`, `HeatwaveError` |
| `src/io.rs` | Proleptic Gregorian day indexing, streaming RFC-4180 CSV reader/writer, deterministic RFC-8259 JSON serializer |
| `src/stats.rs` | Hyndman-Fan Type-7 quantiles, 366-slot circular calendar windowing, pure-Rust `erfc`/`normal_cdf`, bounded Nelder-Mead |
| `src/ehf.rs` | Nairn & Fawcett (2013/2015) `DMI_3`/`DMI_30` EHF prefix-sum kernels, streak detection, Russo et al. (2014/2015) HWMId |
| `src/evt.rs` | Peaks-Over-Threshold exceedance filtering and Generalized Pareto MLE via MoM-initialized Nelder-Mead with `xi -> 0` limit |
| `src/trend.rs` | Tie-corrected Mann-Kendall (`S`, `tau`, `Var(S)`, two-sided `p`), `O(N^2)` quickselect Theil-Sen slope/intercept, annual maxima |
| `src/main.rs` | `heatwaves analyze --input <csv> --out <json>` CLI binary |

## CLI Usage

```bash
cargo build --release
./target/release/heatwaves analyze \
  --input daily.csv \
  --out report.json \
  --baseline-start 1890-01-01 \
  --baseline-end 1919-12-31 \
  --window-half-width 15 \
  --gpd-quantile 0.95
```

Pass `--out -` to emit JSON to standard output.

## Verification & Benchmarks

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release
python3 benchmarks/bench.py --rows 50000 --tol 1e-6
```

Latest measured run on `50,000` daily rows (`benchmarks/results/latest.md`):
- **Release build:** `0.61s` (`0` external crates, `0` unsafe blocks)
- **Wall-clock median (3 trials):** Rust CLI subprocess `18.52 ms` vs pure-Python stdlib `112.39 ms` (`0.1648x` runtime, `6.1x` faster)
- **Numerical parity:** max absolute difference `9.576e-08` across EHF, HWMId, POT GPD `(xi, sigma)`, Mann-Kendall `(S, p)`, and Theil-Sen slope (contract `<= 1e-6`)
