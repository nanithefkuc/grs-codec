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
| Intel Core i7-12700K | Alder Lake (x86-64-v3 + GFNI) | `v3_gfni_crypto` | default features | Linux | 1.100.1 | `165427b` |
| Intel Core i5-1135G7 | Tiger Lake (AVX-512 + GFNI) | `v4x` | `--all-features` (`simd512`) | Linux | 1.100.1 | `165427b` |

| Setting | Value |
| --- | --- |
| Execution | One pinned isolated core, exclusive benchmark lock, ASLR disabled |
| Profile | `[profile.bench]`: thin LTO, one codegen unit |
| Tier evidence | `tests/backend.rs` with `GRS_CODEC_REQUIRE_TIER` passes for each host's tier and build |
| Aggregation | Criterion median per case; each host's cases from one session |
| Dependencies | `fgf` 4.4.0, `poly-ring` 2.2.0, `butterfly-fft` 2.0.6, `structmat` 1.0.2, `linear-code` 0.1.0, `key-equation-engine` 0.1.0 |
| Rust competitors (`benches/competitors.rs`) | `key-equation-engine` 0.1.0, `gf256` 0.3, `reed-solomon` 0.2.1, `reed-solomon-turbo` 0.1.1, `reed-solomon-erasure` 6.0.0 (`simd-accel`), `reed-solomon-simd` 3.1.0 |
| Native competitors (`benchmarks/native`) | ISA-L 2.32.0 (system library); `klauspost/reedsolomon` v1.14.2 (Go 1.27.1, static c-archive) |

## Error correction: RS(255, 223) over GF(2^8)

Decode one 255-symbol received word carrying the stated number of symbol
errors (no erasures). `key-equation-engine` runs Berlekamp–Massey on the same
narrow-sense code; `grs-codec` runs its errors-only syndrome decoder on an
arbitrary-support GRS code.

| Errors | `key-equation-engine` BM (`µs`) | `grs-codec` (`µs`) | `gf256` `rs255w223` (`µs`) | `reed-solomon` (`µs`) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.31 / 10.7 | 7.32 / 16.0 | 52.2 / 84.3 | 42.0 / 69.4 |
| 16 | 5.47 / 12.9 | 9.76 / 20.3 | 58.5 / 95.3 | 46.9 / 77.8 |

## Shard erasure coding over GF(2^8)

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | ISA-L (`µs`) | `klauspost/reedsolomon` (`µs`) | `reed-solomon-turbo` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 0.713 / 0.931 | 0.358 / 0.435 | 0.440 / 0.441 | 1.19 / 1.80 | 0.385 / 0.475 | 1.40 / 2.27 |
| Recover | 20/16 × 1 KiB | 0.648 / 0.868 | 0.386 / 0.473 | 0.440 / 0.447 | 1.53 / 2.60 | 0.443 / 0.541 | 1.59 / 2.48 |
| Encode | 40/32 × 4 KiB | 8.82 / 10.2 | 5.45 / 6.09 | 7.29 / 8.79 | 14.5 / 22.9 | 6.55 / 7.24 | 21.4 / 33.8 |
| Recover | 40/32 × 4 KiB | 8.74 / 9.89 | 5.57 / 6.25 | 7.58 / 9.08 | 15.6 / 23.9 | 6.65 / 7.51 | 22.0 / 34.6 |
| Encode | 192/128 × 4 KiB | 128 / 172 | 93.1 / 156 | 257 / 266 | 472 / 733 | 202 / 220 | 722 / 1,176 |
| Recover | 192/128 × 4 KiB | 201 / 217 | 180 / 203 | 234 / 242 | 465 / 723 | 201 / 220 | 723 / 1,164 |

## Shard erasure coding over GF(2^16)

`reed-solomon-simd` and `klauspost/reedsolomon` (`WithLeopardGF16`) implement
Leopard-RS; `reed-solomon-erasure` uses its `galois_16` module. ISA-L has no
GF(2^16) codec.

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | `klauspost/reedsolomon` Leopard16 (`µs`) | `reed-solomon-simd` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 1.04 / 1.71 | 0.741 / 0.983 | 0.615 / 1.02 | 0.899 / 1.62 | 21.3 / 46.1 |
| Recover | 20/16 × 1 KiB | 1.05 / 1.67 | 0.775 / 1.05 | 426 / 900 | 136 / 245 | 21.6 / 43.2 |
| Encode | 40/32 × 4 KiB | 13.7 / 17.2 | 11.5 / 12.8 | 6.75 / 11.7 | 10.6 / 17.9 | 337 / 732 |
| Recover | 40/32 × 4 KiB | 13.6 / 16.8 | 11.7 / 13.2 | 452 / 939 | 179 / 325 | 337 / 684 |
| Encode | 256/128 × 4 KiB | 133 / 193 | 139 / 192 | 76.6 / 131 | 130 / 199 | - / - |
| Recover | 256/128 × 4 KiB | 289 / 446 | 311 / 409 | 607 / 1,159 | 458 / 834 | - / - |
| Encode | 2048/1024 × 1 KiB | 432 / 612 | 373 / 473 | 238 / 359 | 464 / 549 | - / - |
| Recover | 2048/1024 × 1 KiB | 797 / 1,107 | 887 / 1,186 | 1,072 / 1,752 | 1,892 / 2,133 | - / - |

## Matched tiers on the i5-1135G7: `simd512`

Same session, same host. `v3_gfni_crypto` is the default build; `v4x` is
`--all-features`. The fastest competitor is taken over every library measured
in that session.

| Field | Operation | Geometry | `grs-codec` parity / missing, `v3_gfni_crypto` (`µs`) | `grs-codec` parity / missing, `v4x` (`µs`) | Fastest competitor (`µs`) |
| --- | --- | --- | ---: | ---: | ---: |
| GF(2^8) | Encode | 20/16 × 1 KiB | 0.741 | 0.435 | 0.441 (ISA-L) |
| GF(2^8) | Recover | 20/16 × 1 KiB | 0.670 | 0.473 | 0.447 (ISA-L) |
| GF(2^8) | Encode | 40/32 × 4 KiB | 11.8 | 6.09 | 7.24 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 40/32 × 4 KiB | 11.7 | 6.25 | 7.51 (`reed-solomon-turbo`) |
| GF(2^8) | Encode | 192/128 × 4 KiB | 158 | 156 | 220 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 192/128 × 4 KiB | 345 | 203 | 220 (`reed-solomon-turbo`) |
| GF(2^16) | Encode | 20/16 × 1 KiB | 1.29 | 0.983 | 1.02 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 20/16 × 1 KiB | 1.33 | 1.05 | 43.2 (`reed-solomon-erasure`) |
| GF(2^16) | Encode | 40/32 × 4 KiB | 21.3 | 12.8 | 11.7 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 40/32 × 4 KiB | 21.2 | 13.2 | 325 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 256/128 × 4 KiB | 167 | 192 | 131 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 256/128 × 4 KiB | 388 | 409 | 834 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 2048/1024 × 1 KiB | 490 | 473 | 359 (`klauspost/reedsolomon`) |
| GF(2^16) | Recover | 2048/1024 × 1 KiB | 1,258 | 1,186 | 1,752 (`klauspost/reedsolomon`) |
| GF(2^8) | RS(255, 223), 8 errors | — | 16.0 | 16.0 | 69.4 (`reed-solomon`) |
| GF(2^8) | RS(255, 223), 16 errors | — | 20.4 | 20.3 | 77.8 (`reed-solomon`) |

## Unstable Cells

| Host | Cell | Note |
| --- | --- | --- |
| i7-12700K | GF(2^16) encode 256/128 × 4 KiB (`grs-codec` parity) | Bimodal: 139 in the Rust-competitor process, 110 in the native-harness process of the same session. |
| i7-12700K | GF(2^16) rows (`reed-solomon-erasure`) | About half of the values measured in an earlier session on the same host. |
| i7-12700K | GF(2^16) encode 40/32 × 4 KiB (`reed-solomon-simd`) | Varies across sessions on this host by more than its gap to `grs-codec`. |

## Caveats & Measurement Details

- `grs-codec` is not the fastest library in these rows:
  - GF(2^16) encode: `klauspost/reedsolomon` Leopard16 is faster at every
    geometry on the i7-12700K and at 40/32, 256/128, and 2048/1024 on the
    i5-1135G7; `reed-solomon-simd` is also faster on the i7-12700K at 40/32
    and 256/128.
  - GF(2^8) 20/16 recovery on the i5-1135G7, where ISA-L is faster.
  - The RS(255, 223) panel, where `key-equation-engine`'s narrow-sense
    Berlekamp–Massey decoder is faster than `grs-codec`'s general GRS decoder.
- On the i5-1135G7, the default build (`v3_gfni_crypto`) is additionally
  slower than `reed-solomon-turbo` and ISA-L in GF(2^8) 20/16 and 40/32 encode
  and recovery and in 192/128 recovery (matched-tier table).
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
