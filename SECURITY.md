# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` / `main` | Yes |

## Security Model & Hardening Invariants

`heatwaves` is a zero-dependency, `#![forbid(unsafe_code)]` Rust library and CLI for daily climate series analysis. Untrusted inputs (CSV files, CLI flags, and numerical slices) are treated as adversarial:

- **Memory safety:** `unsafe` code is forbidden crate-wide (`#![forbid(unsafe_code)]`).
- **Bounded allocations:** Single logical CSV records are capped at 1 MiB (`MAX_CSV_RECORD_BYTES`), gapped calendar grid expansion is capped at `5_000_000` days (`MAX_CALENDAR_SPAN`), pairwise Theil-Sen slope allocation uses fallible `try_reserve_exact`, and diagnostic error previews are truncated at UTF-8 character boundaries to 64 bytes (`MAX_ERROR_PREVIEW_BYTES`).
- **Numerical finiteness:** Non-finite (`+/-inf`) inputs, overflowing Neumaier prefix sums, non-finite EHF intermediate differences/products, and overflowing HWMI daily magnitudes are rejected with explicit `HeatwaveError` variants instead of propagating `NaN`/`inf` silently.
- **File safety:** The CLI rejects output paths that alias the input CSV file (canonical path and Unix `dev`/`ino` checks).

## Reporting a Vulnerability

Please report suspected security issues or denial-of-service vectors privately via GitHub Security Advisories on `anuragmanoj/heatwaves`, or open a minimal reproduction issue if the finding is non-sensitive.

Include:
- Affected function, CLI flag, or input format
- Minimal reproducible input or test case
- Observed behavior vs expected error handling

Reports are acknowledged within 7 days and fixed with a regression test in `tests/adversarial.rs`.
