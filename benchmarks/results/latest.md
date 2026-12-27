# Benchmark & Parity Verification Results

- **Rows:** `50,000` daily observations (1890-01-01 to 1919-12-31 baseline)
- **Release Build:** `0.578s`
- **Pure Python (median of 3):** `114.29 ms`
- **Rust CLI Subprocess (median of 3):** `16.63 ms`
- **Runtime Ratio (Rust / Python):** `0.1456x` (`6.9x` faster; contract `< 0.25x`)
- **Max Absolute Diff:** `9.576e-08` on `gpd.sigma` (contract `<= 1e-06`)

| Metric | Pure Python | Rust CLI | Abs Diff |
| :--- | ---: | ---: | ---: |
| EHF `t_95` | `28.13259500` | `28.13259500` | `0.00e+00` |
| EHF `max_ehf` | `215.55534096` | `215.55534096` | `0.00e+00` |
| EHF `sum_positive_ehf` | `32174.799441` | `32174.799441` | `0.00e+00` |
| HWMI `peak_hwmi` | `15.09488347` | `15.09488347` | `1.78e-15` |
| HWMI `total_hwmi` | `377.513927` | `377.513927` | `2.84e-13` |
| GPD `xi` | `-0.08689194` | `-0.08689194` | `1.03e-09` |
| GPD `sigma` | `2.67634287` | `2.67634296` | `9.58e-08` |
| MK `S` | `1972.0` | `1972.0` | `0.00e+00` |
| MK `p_value` | `2.44764467e-04` | `2.44764467e-04` | `0.00e+00` |
| Theil-Sen `sen_slope` | `0.02185514` | `0.02185514` | `0.00e+00` |
