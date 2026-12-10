# AGENTS.md — `grs-codec`

Crate-local operating guide for `grs-codec` (shared ecosystem rules live in root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md` (empty; the crate is `#![forbid(unsafe_code)]`).
- **Benchmarks:** `BENCHMARKS.md` (competitor panel); this crate owns no SIMD kernels and delegates field/polynomial work to lower crates.

---

## Scope & Ecosystem Role

`grs-codec` owns ordered projective generalized Reed–Solomon (GRS) parameters, message maps, erasure recovery plans, bounded-distance decoding, and independent-column shard batching.

- **Genus-0 feed into `ag-codes`:** `grs-codec` is the genus-0 (projective line) codec that `ag-codes` adapts for genus-0 AG codes `C_L(D, G)` / `C_Ω(D, G)`. Keep `grs-codec` completely free of `funcfield` or positive-genus curve dependencies.
- **Layer boundaries:** Generic linear-code capabilities and decoder traits belong to `linear-code`; field, matrix, polynomial, structured-matrix, and additive-transform algebra remain in `fgf`, `gfm`, `poly-ring`, `structmat`, and `butterfly-fft`; key-equation solving and rational reconstruction belong to `key-equation-engine`. Additive-FFT routes are reachable only through the `BinaryField`-bounded `new_binary` constructors and must stay byte-identical to the dense matrix routes.

## Workflow

Edition 2024, MSRV 1.93, MIT. Follow the ecosystem root's remote-only build/test policy (`U1`); run `just --list` on a compute node for the exact recipe surface:

- `just doctor` — verify required tools and toolchains.
- `just test [ARGS]` / `just test tiers` — host tests, or one process per tier in `scripts/common.sh`'s `TIERS`.
- `just validate` / `just validate <check>` — full PR gate or one check (`lint`, `doc`, `deps`, `features`, `miri`, `coverage`, `api`, `msrv`, `cross`, `package`, `publish-dry`).
- `just api-update` — regenerate the committed `api/` inventory (only inside an authorized API change).
- `just bench <mode> [ARGS]` — `codec` and `competitors` targets under `etale-bench`, pinned to `ETALE_CORE` (`B2`); see `BENCHMARKS.md`.

Scalar `--no-default-features`, default, and `--features matrix` builds must all work. Forced-tier and Intel SDE coverage runs set `GRS_CODEC_REQUIRE_TIER`; `tests/backend.rs` fails closed when `fgf` resolves a different tier. Coverage is gated at ≥95% lines with no exclusions. No unsafe code, local dispatch, hidden upstream internals, or placeholder features.

## Public Modules (`A1`, `A2`)

Closed initial set: `code`, `encode`, `recover`, `decode`, `batch`, `error`. Dense matrix conversion (`GrsCode::to_dense`) is gated by `matrix`. Public items have one canonical module path; there are no root re-exports. Internal algebra helpers compose `poly-ring` rather than re-implementing polynomial arithmetic.

## Conventions

Finite symbols are `v_i · f(alpha_i)`; infinity is `v_i` times the coefficient at the fixed degree `k - 1`. Coefficient messages are low-degree-first and exactly `k` symbols. Systematic information coordinates are ordered. Shards contain independent scalar codewords by column, with canonical emitted byte lanes. No collaborative decoding, framing, streaming state, or named-standard compatibility is implied.

## Error Classification (`A3`)

| Condition | Outcome |
| --- | --- |
| Geometry, lengths, repeated/out-of-range coordinate indices, or wrong workspace shape | Contextual panic |
| Duplicate evaluation points, zero multipliers, or wrong supplied root order | Checked `error::Error` construction outcome |
| Insufficient survivors, inconsistent observations, non-codewords, or failed reconstruction | Typed `error::Error` data outcome; failed scalar operations leave output unchanged |
| Allocation errors where lower APIs expose them | `error::Error::Allocation`; no universal recoverable-OOM or zero-allocation promise |
