# Changelog

## Unreleased

### Added

- Projective GRS construction, coefficient and ordered systematic encoding/extraction, checked erasure recovery and bounded-distance errors-and-erasures decoding.
- Explicit scaled-Cauchy, full cyclic and consecutive-check parameter conventions; dual, puncture, shorten and permutation maps.
- Independent-column shard encoding/recovery/decoding with canonical output; shard decoding reports per-column outcomes, and shard recovery returns one `ShardRecoveryReport` with surplus-rejected columns listed by `BatchWorkspace::recovery_failed_columns`.
- `ShardEncoder::new_binary` and `BatchWorkspace::new_binary` route binary-field shard encoding and erasure recovery on the `GrsCode::indexed` support through additive-FFT schedules (via `butterfly-fft`) when estimated cheaper than the dense matrix; output is byte-identical to the matrix route.
- Errors-only decoding of finite-support codes runs syndrome decoding (Berlekamp–Massey via `key-equation-engine`); erasures and codes with a point at infinity keep the Gao decoder.
- Optional dense-code materialization and no-std scalar execution.
