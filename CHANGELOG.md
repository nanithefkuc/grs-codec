# Changelog

## [Unreleased]

## [0.1.1] - 2026-12-25

### Changed

- Migrated integration tests to `wchannel v0.2.1`.
- Added shifted complete-coset additive recovery, contiguous-output shard fast paths, single-backend recovery caching (`RecoveryBackend`), bounded prepared affine Cauchy parity maps for scalar systematic encoding and erasure recovery, and 64-byte padded syndrome/Chien buffers with lane-parallel Forney evaluation; refreshed `BENCHMARKS.md`.
- Produced scaled-Cauchy recovery coefficients directly in source-major order via transposed Cauchy descriptors and existing row-combination helpers, avoiding temporary inverse transposition during recovery binding. [#13](https://github.com/nanithefkuc/grs-codec/issues/13).

## [0.1.0] - 2026-12-21

### Added

- Projective GRS construction, coefficient and ordered systematic encoding/extraction, checked erasure recovery and bounded-distance errors-and-erasures decoding.
- Explicit scaled-Cauchy, full cyclic and consecutive-check parameter conventions; dual, puncture, shorten and permutation maps.
- Independent-column shard encoding/recovery/decoding with canonical output; shard decoding reports per-column outcomes, and shard recovery returns one `ShardRecoveryReport` with surplus-rejected columns listed by `BatchWorkspace::recovery_failed_columns`.
- `ShardEncoder::new_binary` and `BatchWorkspace::new_binary` route binary-field shard encoding and erasure recovery on the `GrsCode::indexed` support through additive-FFT schedules (via `butterfly-fft`) when estimated cheaper than the dense matrix; output is byte-identical to the matrix route.
- Errors-only decoding of finite-support codes runs syndrome decoding (Berlekamp–Massey via `key-equation-engine`); erasures and codes with a point at infinity keep the Gao decoder.
- Optional dense-code materialization and no-std scalar execution.

### Changed

- Updated runtime dependencies to SemVer caret floors (`fgf` 4.5.0, `butterfly-fft` 2.1.0, `gfm` 2.3.0, `linear-code` 0.2.1, `poly-ring` 2.5.0, `structmat` 1.1.0, and `key-equation-engine` 0.1.1) and set `PYTHONDONTWRITEBYTECODE: "1"` in the publish workflow.
- Reused additive-FFT row scratch across steady-state shard recovery (`BatchWorkspace`) and per-thread `std` encoding, shrunk non-in-place parity scratch to one coset, adopted L1/L2-aware chunk tiling, replaced wide (`k > 64`) source-pointer heap allocations in `BatchWorkspace`-backed shard paths with chunked prepared matrices and tiered stack windows, and recalibrated additive `butterfly_weight` for `butterfly-fft` 2.1.0 (`#8`).
- Replaced `O(e^2)` Forney pairwise products and per-error inversions in `SyndromeDecoder` with cached `inverse_points`, cached `inverse_duals`, formal-derivative evaluation (odd-degree terms only in characteristic two) with Montgomery batch inversion, and dropped the redundant scalar syndrome re-verification pass while keeping exact miscorrection rejection (`#9`).
- Refreshed `BENCHMARKS.md` from paired interleaved sessions across Alder Lake (`v3_gfni_crypto`) and Tiger Lake (`v4x`) compute hosts.
