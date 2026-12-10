# `grs-codec` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root and
owns zero `unsafe`: architecture-specific kernels live upstream in `fgf`,
`gfm`, `butterfly-fft`, `poly-ring`, `structmat`, `linear-code`, and
`key-equation-engine`. The attribute covers `src/` and its in-module tests;
`tests/` and `benches/` contain no `unsafe` either.

The repository has no surviving `unsafe` residue. Any new `unsafe` requires a
per-item `#[allow(unsafe_code)]`, an adjacent `SINCE–THUS` safety proof, and an
entry here.

| Where | Why unsafe remains |
| --- | --- |
| — | None. |

`MIRI` is empty: the crate owns no `unsafe`, so `just validate miri` reports
and skips.
