# Benchmarks

## How to Read These Results

- Host order in every cell: `i7-12700K / i5-1135G7` (see Hosts). `-` means not
  measured or unsupported.
- Main tables report each host's native best tier from the `--all-features`
  (`simd512`) build: `v3_gfni_crypto` on the i7-12700K and `v4x` on the
  i5-1135G7. The matched-tier table isolates `simd512` on the i5-1135G7 via
  `SIMD_BACKEND=v3_gfni_crypto` in the same session. Competitor libraries
  select their own SIMD paths at runtime.
- Direction: lower time is better. Units are in the column headers.
- Shard geometry `n/k × size`: `k` source shards, `n - k` parity shards, each
  shard `size` bytes. Recovery erases the first `n - k` shards (all of them
  source shards) and reconstructs them from the remaining `k`.
- `grs-codec` columns: **full** writes every output shard (`encode_into`,
  `recover_shards_into`); **parity / missing** writes only the parity shards on
  encode (`encode_parity_contiguous_into`) and only the erased shards on
  recovery (`recover_missing_contiguous_into`). Competitors produce the shards
  their API requires (parity on encode, erased shards on recovery).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | Build | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Alder Lake (Golden Cove, x86-64-v3 + GFNI) | `v3_gfni_crypto` | `--all-features` (`simd512`) | Linux | 1.100.1 | `a4b1150` (working tree) |
| Intel Core i5-1135G7 | Tiger Lake (Willow Cove, AVX-512 + GFNI) | `v4x` | `--all-features` (`simd512`) | Linux | 1.100.1 | `a4b1150` (working tree) |
| ARMv9-A (aarch64) | - | unverified | - | - | - | - |

| Setting | Value |
| --- | --- |
| Execution | One pinned isolated core, exclusive benchmark lock (`precision`), ASLR disabled (`setarch -R`), `RAYON_NUM_THREADS=1`, `GOMAXPROCS=1` |
| Profile | `[profile.bench]`: thin LTO, one codegen unit; 30 samples, 0.3 s warmup, 0.8 s measurement |
| Tier evidence | `tests/backend.rs` with `GRS_CODEC_REQUIRE_TIER` passes for each host's tier |
| Aggregation | Median of the two candidate arms from one interleaved ABBA session (`base`/`cand`/`cand`/`base`) per host |
| Dependencies | `fgf` 4.5.1, `poly-ring` 2.5.0, `butterfly-fft` 2.1.0, `structmat` 1.1.0, `linear-code` 0.2.1, `key-equation-engine` 0.1.1, `gfm` 2.3.0 |
| Rust competitors (`benches/competitors.rs`) | `key-equation-engine` 0.1.1, `gf256` 0.3.1, `reed-solomon` 0.2.1, `reed-solomon-turbo` 0.1.1, `reed-solomon-erasure` 6.0.0 (`simd-accel`), `reed-solomon-simd` 3.1.0 |
| Native competitors (`benchmarks/native`) | ISA-L 2.32.0 (system library); `klauspost/reedsolomon` v1.14.2 (static c-archive) |

## Error correction: RS(255, 223) over GF(2^8)

Decode one 255-symbol received word carrying the stated number of symbol
errors (no erasures). `key-equation-engine` runs Berlekamp–Massey on the same
narrow-sense code; `grs-codec` runs its errors-only syndrome decoder on an
arbitrary-support GRS code with padded check buffers and lane-parallel Forney
evaluation.

| Errors | `key-equation-engine` BM (`µs`) | `grs-codec` (`µs`) | `gf256` `rs255w223` (`µs`) | `reed-solomon` (`µs`) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.07 / 1.98 | 0.960 / 1.90 | 52.1 / 84.3 | 42.0 / 69.3 |
| 16 | 1.67 / 3.06 | 1.49 / 2.79 | 58.4 / 95.2 | 46.9 / 77.6 |

## Scalar operations: RS(255, 223) over GF(2^8)

Single-word operations from `benches/codec.rs`. Systematic encoding and
fixed-pattern erasure recovery use the bounded prepared affine Cauchy parity
map when eligible, falling back to polynomial interpolation for projective
points or oversized maps.

| Operation | `i7-12700K / i5-1135G7` (`µs`) |
| --- | ---: |
| `encode_coefficient` | 1.36 / 2.23 |
| `encode_systematic` | 0.271 / 0.462 |
| `recover_8_erasures` (fixed pattern) | 0.481 / 0.786 |
| `decode_8_errors` | 0.986 / 1.86 |
| `contains` | 20.9 / 41.9 |
| `extract_coefficients` | 20.8 / 42.1 |
| `control_extract_systematic` | 0.0575 / 0.114 |

## Shard erasure coding over GF(2^8)

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | ISA-L (`µs`) | `klauspost/reedsolomon` (`µs`) | `reed-solomon-turbo` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 0.577 / 0.751 | 0.357 / 0.430 | 0.434 / 0.445 | 1.19 / 1.80 | 0.390 / 0.472 | 1.39 / 2.23 |
| Recover | 20/16 × 1 KiB | 0.584 / 0.788 | 0.366 / 0.442 | 0.439 / 0.455 | 1.53 / 2.60 | 0.430 / 0.543 | 1.58 / 2.50 |
| Encode | 40/32 × 4 KiB | 8.67 / 9.66 | 5.54 / 6.04 | 8.09 / 8.77 | 14.9 / 23.0 | 6.78 / 7.55 | 21.5 / 37.0 |
| Recover | 40/32 × 4 KiB | 8.77 / 9.63 | 5.70 / 6.04 | 7.57 / 8.97 | 15.0 / 24.2 | 6.86 / 7.43 | 21.9 / 34.8 |
| Encode | 192/128 × 4 KiB | 77.0 / 112 | 57.5 / 80.9 | 278 / 267 | 466 / 734 | 232 / 240 | 722 / 1,176 |
| Recover | 192/128 × 4 KiB | 77.8 / 107 | 58.5 / 77.4 | 277 / 263 | 472 / 727 | 221 / 238 | 725 / 1,185 |

## Shard erasure coding over GF(2^16)

`reed-solomon-simd` and `klauspost/reedsolomon` (`WithLeopardGF16`) implement
Leopard-RS; `reed-solomon-erasure` uses its `galois_16` module. ISA-L has no
GF(2^16) codec.

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | `klauspost/reedsolomon` Leopard16 (`µs`) | `reed-solomon-simd` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 0.936 / 1.60 | 0.745 / 0.975 | 0.586 / 0.998 | 0.956 / 1.61 | 21.4 / 44.6 |
| Recover | 20/16 × 1 KiB | 0.962 / 1.59 | 0.752 / 0.997 | 427 / 901 | 134 / 246 | 21.6 / 44.8 |
| Encode | 40/32 × 4 KiB | 13.1 / 16.6 | 11.1 / 13.1 | 6.68 / 10.9 | 11.2 / 17.9 | 337 / 709 |
| Recover | 40/32 × 4 KiB | 13.3 / 17.0 | 11.3 / 13.2 | 452 / 940 | 178 / 326 | 337 / 707 |
| Encode | 256/128 × 4 KiB | 106 / 155 | 82.4 / 124 | 77.8 / 128 | 111 / 196 | - / - |
| Recover | 256/128 × 4 KiB | 112 / 155 | 88.9 / 124 | 606 / 1,160 | 566 / 892 | - / - |
| Encode | 2048/1024 × 1 KiB | 289 / 436 | 246 / 372 | 303 / 368 | 435 / 600 | - / - |
| Recover | 2048/1024 × 1 KiB | 307 / 415 | 266 / 358 | 1,072 / 1,752 | 1,790 / 2,117 | - / - |

## Matched tiers on the i5-1135G7: `simd512`

Same session, same host. `v3_gfni_crypto` is selected via `SIMD_BACKEND` on
the `--all-features` binary; `v4x` is the host's native tier. The fastest
competitor is taken over every library measured in that session.

| Field | Operation | Geometry | `grs-codec` parity / missing, `v3_gfni_crypto` (`µs`) | `grs-codec` parity / missing, `v4x` (`µs`) | Fastest competitor (`µs`) |
| --- | --- | --- | ---: | ---: | ---: |
| GF(2^8) | Encode | 20/16 × 1 KiB | 0.657 | 0.430 | 0.445 (ISA-L) |
| GF(2^8) | Recover | 20/16 × 1 KiB | 0.638 | 0.442 | 0.455 (ISA-L) |
| GF(2^8) | Encode | 40/32 × 4 KiB | 11.4 | 6.04 | 7.55 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 40/32 × 4 KiB | 12.0 | 6.04 | 7.43 (`reed-solomon-turbo`) |
| GF(2^8) | Encode | 192/128 × 4 KiB | 80.1 | 80.9 | 240 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 192/128 × 4 KiB | 79.6 | 77.4 | 238 (`reed-solomon-turbo`) |
| GF(2^16) | Encode | 20/16 × 1 KiB | 1.29 | 0.975 | 0.998 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 20/16 × 1 KiB | 1.30 | 0.997 | 44.8 (`reed-solomon-erasure`) |
| GF(2^16) | Encode | 40/32 × 4 KiB | 20.8 | 13.1 | 10.9 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 40/32 × 4 KiB | 20.8 | 13.2 | 326 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 256/128 × 4 KiB | 136 | 124 | 128 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 256/128 × 4 KiB | 157 | 124 | 892 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 2048/1024 × 1 KiB | 407 | 372 | 368 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 2048/1024 × 1 KiB | 415 | 358 | 1,752 (`klauspost/reedsolomon`) |
| GF(2^8) | RS(255, 223), 8 errors | - | 1.96 | 1.90 | 1.98 (`key-equation-engine`) |
| GF(2^8) | RS(255, 223), 16 errors | - | 2.85 | 2.79 | 3.06 (`key-equation-engine`) |

## Unstable Cells

| Host | Cell | Note |
| --- | --- | --- |
| i7-12700K | GF(2^8) encode / recover 192/128 × 4 KiB (`grs-codec` parity / missing) | Bimodal spread across arms and harnesses (`competitors` vs `benchmarks/native`). |
| i7-12700K | GF(2^8) 40/32 × 4 KiB (ISA-L) & GF(2^16) 2048/1024 × 1 KiB (`klauspost` Leopard16) | Untouched competitor binaries showed cross-binary placement and bimodality shifts between arms. |
| i7-12700K | GF(2^16) recover 256/128 × 4 KiB & 2048/1024 × 1 KiB (`grs-codec` missing) | Spread between the two candidate arms in the same session. |
| i5-1135G7 | GF(2^8) 192/128 & GF(2^16) 256/128, 2048/1024 wide encode / recover | Sensitive to laptop thermal settling and binary placement across rounds; no reproducible wide-encode improvement or regression is established. |
| i5-1135G7 | GF(2^8) 20/16 × 1 KiB recover missing (`grs-codec` vs ISA-L) | Competitive with ISA-L across the two harnesses (`competitors` and `benchmarks/native`), not an unconditional lead in every harness. |

## Caveats & Measurement Details

- Wide recovery geometries (`GF(2^8)` 192/128, `GF(2^16)` 256/128 and
  2048/1024) erase complete aligned cosets leaving exactly `k` survivors, so
  `grs-codec` selects shifted complete-coset additive recovery. Unstructured
  or scattered erasure patterns fall back to generic additive or dense matrix
  recovery.
- `grs-codec` is not the fastest library in every row:
  - GF(2^16) encode: `klauspost/reedsolomon` Leopard16 leads at 20/16, 40/32,
    and 256/128 on the i7-12700K and at 40/32 and 2048/1024 on the i5-1135G7.
  - On the i5-1135G7, `v3_gfni_crypto` is slower than `reed-solomon-turbo` and
    ISA-L in GF(2^8) 20/16 and 40/32 encode and recovery (matched-tier table).
  - Scalar `contains` and `extract_coefficients` still interpolate on every
    call rather than using a prepared parity check.
- `control_extract_systematic` shifted faster on the i7-12700K alongside the
  `SystematicEncoder` layout change while staying flat on the i5-1135G7.
- ISA-L uses its Cauchy generator (`gf_gen_cauchy1_matrix`) and prepared
  decode tables: the surviving-row inverse is computed once per erasure
  pattern outside the timed region, as `grs-codec`'s recovery plan is.
  `klauspost/reedsolomon` caches its inverted recovery matrix internally.
- `klauspost/reedsolomon` runs single-threaded (`WithMaxGoroutines(1)`) in the
  same pinned process; each Criterion batch is one foreign call that loops
  inside Go, so call overhead is amortized. The library makes small internal
  allocations per operation.
- `reed-solomon-erasure` is omitted from the wide geometries (GF(2^16)
  256/128 and 2048/1024): its encoding and recovery are quadratic in the shard
  count.
- Every shard route verifies byte-identical output before timing; competitor
  setups encode and verify outside the timed region.
- Bench targets: `codec` (this crate's own scalar and shard operations),
  `competitors` (Rust libraries), and the dev-only, never-published
  `benchmarks/native` harness (ISA-L and `klauspost/reedsolomon`; needs the
  system ISA-L library with pkg-config, a Go toolchain, and a C compiler).
- Reproduce on a compute node under the exclusive benchmark lock, pinned to
  `ETALE_CORE`: `just bench save competitors` / `just bench compare
  competitors` (see `just bench help`) builds with `--all-features`, the
  `simd512` build; `just bench native` runs the native harness; `SIMD_BACKEND`
  selects downgraded tiers for matched-tier runs.
