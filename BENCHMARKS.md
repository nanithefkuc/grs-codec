# Benchmarks

## How to Read These Results

- Host order in every cell: `i7-12700K / i5-1135G7` (see Hosts). `-` means not
  measured.
- Main tables report each host's native best tier: `v3_gfni_crypto` on the
  i7-12700K and `v4x` on the i5-1135G7 (`--all-features`, which enables
  `simd512`). The matched-tier table isolates the `simd512` kernels on the
  i5-1135G7. Competitor libraries select their own SIMD paths at runtime.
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
| Intel Core i7-12700K | Alder Lake (Golden Cove, x86-64-v3 + GFNI) | `v3_gfni_crypto` | default features | Linux | 1.100.1 | `165427b` (working tree) |
| Intel Core i5-1135G7 | Tiger Lake (Willow Cove, AVX-512 + GFNI) | `v4x` | `--all-features` (`simd512`) | Linux | 1.100.1 | `165427b` (working tree) |

| Setting | Value |
| --- | --- |
| Execution | One pinned isolated core, exclusive benchmark lock, ASLR disabled (`setarch -R`) |
| Profile | `[profile.bench]`: thin LTO, one codegen unit |
| Tier evidence | `tests/backend.rs` with `GRS_CODEC_REQUIRE_TIER` passes for each host's tier and build |
| Aggregation | Median of two interleaved ABBA rounds per case (`base`/`cand2`, then `cand2`/`base`); each host's cases from one session |
| Dependencies | `fgf` 4.5.1, `poly-ring` 2.5.0, `butterfly-fft` 2.1.0, `structmat` 1.1.0, `linear-code` 0.2.1, `key-equation-engine` 0.1.1, `gfm` 2.3.0 |
| Rust competitors (`benches/competitors.rs`) | `key-equation-engine` 0.1.1, `gf256` 0.3.1, `reed-solomon` 0.2.1, `reed-solomon-turbo` 0.1.1, `reed-solomon-erasure` 6.0.0 (`simd-accel`), `reed-solomon-simd` 3.1.0 |
| Native competitors (`benchmarks/native`) | ISA-L 2.32.0 (system library); `klauspost/reedsolomon` v1.14.2 (static c-archive) |

## Error correction: RS(255, 223) over GF(2^8)

Decode one 255-symbol received word carrying the stated number of symbol
errors (no erasures). `key-equation-engine` runs Berlekamp–Massey on the same
narrow-sense code; `grs-codec` runs its errors-only syndrome decoder on an
arbitrary-support GRS code.

| Errors | `key-equation-engine` BM (`µs`) | `grs-codec` (`µs`) | `gf256` `rs255w223` (`µs`) | `reed-solomon` (`µs`) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.03 / 1.97 | 1.25 / 2.45 | 52.2 / 84.6 | 41.7 / 69.5 |
| 16 | 1.63 / 3.01 | 2.58 / 5.13 | 59.1 / 95.7 | 46.8 / 77.9 |

## Shard erasure coding over GF(2^8)

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | ISA-L (`µs`) | `klauspost/reedsolomon` (`µs`) | `reed-solomon-turbo` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 0.644 / 0.873 | 0.358 / 0.426 | 0.440 / 0.448 | 1.19 / 1.80 | 0.386 / 0.479 | 1.39 / 2.17 |
| Recover | 20/16 × 1 KiB | 0.672 / 0.934 | 0.377 / 0.481 | 0.443 / 0.447 | 1.53 / 2.59 | 0.423 / 0.548 | 1.59 / 2.61 |
| Encode | 40/32 × 4 KiB | 8.80 / 10.3 | 5.42 / 6.11 | 7.42 / 8.86 | 14.5 / 23.8 | 6.59 / 7.56 | 21.6 / 36.5 |
| Recover | 40/32 × 4 KiB | 8.85 / 9.88 | 5.58 / 6.15 | 8.21 / 8.97 | 15.1 / 24.3 | 6.65 / 7.61 | 21.9 / 34.7 |
| Encode | 192/128 × 4 KiB | 72.2 / 108 | 53.6 / 80.1 | 270 / 268 | 476 / 735 | 218 / 239 | 721 / 1,174 |
| Recover | 192/128 × 4 KiB | 184 / 247 | 166 / 218 | 257 / 258 | 466 / 725 | 215 / 238 | 724 / 1,165 |

## Shard erasure coding over GF(2^16)

`reed-solomon-simd` and `klauspost/reedsolomon` (`WithLeopardGF16`) implement
Leopard-RS; `reed-solomon-erasure` uses its `galois_16` module. ISA-L has no
GF(2^16) codec.

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | `klauspost/reedsolomon` Leopard16 (`µs`) | `reed-solomon-simd` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 1.02 / 1.70 | 0.770 / 0.998 | 0.592 / 0.985 | 0.909 / 1.64 | 21.4 / 44.6 |
| Recover | 20/16 × 1 KiB | 1.04 / 1.72 | 0.760 / 1.04 | 426 / 902 | 137 / 245 | 21.6 / 43.4 |
| Encode | 40/32 × 4 KiB | 13.8 / 17.3 | 11.4 / 13.1 | 6.99 / 11.3 | 11.2 / 18.6 | 337 / 709 |
| Recover | 40/32 × 4 KiB | 13.7 / 16.9 | 11.7 / 13.3 | 452 / 939 | 188 / 327 | 338 / 684 |
| Encode | 256/128 × 4 KiB | 113 / 146 | 90.3 / 116 | 77.3 / 129 | 120 / 194 | - / - |
| Recover | 256/128 × 4 KiB | 235 / 308 | 215 / 279 | 606 / 1,159 | 564 / 890 | - / - |
| Encode | 2048/1024 × 1 KiB | 303 / 414 | 261 / 349 | 239 / 359 | 459 / 590 | - / - |
| Recover | 2048/1024 × 1 KiB | 730 / 1,047 | 686 / 986 | 1,072 / 1,750 | 1,962 / 2,069 | - / - |

## Matched tiers on the i5-1135G7: `simd512`

Same session, same host. `v3_gfni_crypto` is the default build; `v4x` is
`--all-features`. The fastest competitor is taken over every library measured
in that session.

| Field | Operation | Geometry | `grs-codec` parity / missing, `v3_gfni_crypto` (`µs`) | `grs-codec` parity / missing, `v4x` (`µs`) | Fastest competitor (`µs`) |
| --- | --- | --- | ---: | ---: | ---: |
| GF(2^8) | Encode | 20/16 × 1 KiB | 0.676 | 0.426 | 0.448 (ISA-L) |
| GF(2^8) | Recover | 20/16 × 1 KiB | 0.670 | 0.481 | 0.447 (ISA-L) |
| GF(2^8) | Encode | 40/32 × 4 KiB | 11.4 | 6.11 | 7.56 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 40/32 × 4 KiB | 12.0 | 6.15 | 7.61 (`reed-solomon-turbo`) |
| GF(2^8) | Encode | 192/128 × 4 KiB | 90.4 | 80.1 | 239 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 192/128 × 4 KiB | 235 | 218 | 238 (`reed-solomon-turbo`) |
| GF(2^16) | Encode | 20/16 × 1 KiB | 1.32 | 0.998 | 0.985 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 20/16 × 1 KiB | 1.33 | 1.04 | 43.4 (`reed-solomon-erasure`) |
| GF(2^16) | Encode | 40/32 × 4 KiB | 20.4 | 13.1 | 11.3 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 40/32 × 4 KiB | 20.7 | 13.3 | 327 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 256/128 × 4 KiB | 134 | 116 | 129 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 256/128 × 4 KiB | 338 | 279 | 890 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 2048/1024 × 1 KiB | 413 | 349 | 359 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 2048/1024 × 1 KiB | 1,150 | 986 | 1,750 (`klauspost/reedsolomon`) |
| GF(2^8) | RS(255, 223), 8 errors | — | 2.43 | 2.45 | 69.5 (`reed-solomon`) |
| GF(2^8) | RS(255, 223), 16 errors | — | 5.06 | 5.13 | 77.9 (`reed-solomon`) |

## Unstable Cells

| Host | Cell | Note |
| --- | --- | --- |
| i7-12700K | GF(2^8) encode / recover 40/32 × 4 KiB (`grs-codec` parity / missing) | Reports 5.42 / 5.58 in the Rust-competitor process vs 6.03 / 6.07 in the native-harness process of the same session. |
| i7-12700K | GF(2^8) encode / recover 192/128 × 4 KiB (`grs-codec` parity / missing) | Varies between rounds (53.7 / 65.2 encode and 151 / 180 recover across the two harnesses). |
| i7-12700K | GF(2^16) encode 256/128 × 4 KiB & 2048/1024 × 1 KiB (`grs-codec` parity) | Spread of ~10% between ABBA rounds (`83.7–97.0` and `247–275`). |
| i5-1135G7 | GF(2^16) encode / recover 256/128 × 4 KiB & 2048/1024 × 1 KiB (`grs-codec` parity / missing) | Spread of ~10% between ABBA rounds due to laptop thermal/boost drift. |

## Caveats & Measurement Details

- `grs-codec` is not the fastest library in every row:
  - GF(2^16) encode: `klauspost/reedsolomon` Leopard16 is faster at every
    geometry on the i7-12700K and at 20/16 and 40/32 on the i5-1135G7 (while
    `grs-codec` leads at 256/128 and 2048/1024 on the i5-1135G7).
  - GF(2^8) 20/16 recovery on the i5-1135G7, where ISA-L is faster.
  - The RS(255, 223) panel, where `key-equation-engine`'s narrow-sense
    Berlekamp–Massey decoder is faster than `grs-codec`'s general GRS decoder.
- On the i5-1135G7, lowering the shared additive `butterfly_weight` to `12`
  moves GF(2^8) 192/128 encode to `m = 64` (faster on both hosts) and opts
  GF(2^8) 192/128 recovery into `AdditiveRecoverer`, which is faster on the
  i7-12700K (`v3_gfni_crypto`) and slightly slower than the dense route on the
  i5-1135G7 (`v4x`).
- On the i5-1135G7, the default build (`v3_gfni_crypto`) is additionally
  slower than `reed-solomon-turbo` and ISA-L in GF(2^8) 20/16 and 40/32 encode
  and recovery (matched-tier table).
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
  system ISA-L library with pkg-config, a Go toolchain, and a C compiler). Its
  `grs-codec` rows, measured in the same process as the native libraries,
  agree with the `competitors` rows except the unstable cell above.
- Reproduce on a compute node under the exclusive benchmark lock, pinned to
  `ETALE_CORE`: `just bench save competitors` / `just bench compare
  competitors` (see `just bench help`) builds with `--all-features`, the
  `simd512` build; `just bench native` runs the native harness; the
  default-feature rows come from `cargo bench --bench competitors` under the
  same lock and pinning.
