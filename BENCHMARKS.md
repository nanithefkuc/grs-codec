# Benchmarks

## How to Read These Results

- Host order in every cell: `i7-12700K / i5-1135G7` (see Hosts). `-` means not
  measured.
- Main tables report each host's native best tier: `v3_gfni_crypto` on the
  i7-12700K (default features) and `v4x` on the i5-1135G7 (`--all-features`,
  which enables `simd512`). The matched-tier table below isolates the
  `simd512` kernels on the i5-1135G7.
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
| Intel Core i7-12700K | Alder Lake (x86-64-v3 + GFNI) | `v3_gfni_crypto` | default features | Linux | 1.100.1 | `2730926`¹ |
| Intel Core i5-1135G7 | Tiger Lake (AVX-512 + GFNI) | `v4x` | `--all-features` (`simd512`) | Linux | 1.100.1 | `2730926` |

¹ Measured on the pre-import development tree, which differs from `2730926`
only in formatting and lint attributes.

| Setting | Value |
| --- | --- |
| Execution | One pinned isolated core, exclusive benchmark lock, ASLR disabled |
| Profile | `[profile.bench]`: thin LTO, one codegen unit |
| Tier evidence | `tests/backend.rs` with `GRS_CODEC_REQUIRE_TIER` passes for each host's tier and build |
| Aggregation | Criterion median per case; each host's cases from one session |
| Dependencies | `fgf` 4.4.0, `poly-ring` 2.2.0, `butterfly-fft` 2.0.6, `structmat` 1.0.2, `linear-code` 0.1.0, `key-equation-engine` 0.1.0 |
| Competitors | `key-equation-engine` 0.1.0, `gf256` 0.3, `reed-solomon` 0.2.1, `reed-solomon-turbo` 0.1.1, `reed-solomon-erasure` 6.0.0 (`simd-accel`), `reed-solomon-simd` 3.1.0 |

## Error correction: RS(255, 223) over GF(2^8)

Decode one 255-symbol received word carrying the stated number of symbol
errors (no erasures). `key-equation-engine` runs Berlekamp–Massey on the same
narrow-sense code; `grs-codec` runs its errors-only syndrome decoder on an
arbitrary-support GRS code.

| Errors | `key-equation-engine` BM (`µs`) | `grs-codec` (`µs`) | `gf256` `rs255w223` (`µs`) | `reed-solomon` (`µs`) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.47 / 10.7 | 7.45 / 15.9 | 51.6 / 84.3 | 41.8 / 69.4 |
| 16 | 5.46 / 13.0 | 9.75 / 20.3 | 57.0 / 95.4 | 47.2 / 77.5 |

## Shard erasure coding over GF(2^8)

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | `reed-solomon-turbo` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 0.673 / 0.927 | 0.348 / 0.436 | 0.381 / 0.474 | 1.40 / 2.20 |
| Recover | 20/16 × 1 KiB | 0.682 / 0.875 | 0.373 / 0.468 | 0.429 / 0.542 | 1.58 / 2.51 |
| Encode | 40/32 × 4 KiB | 8.67 / 10.2 | 5.97 / 6.09 | 6.73 / 7.28 | 21.6 / 33.8 |
| Recover | 40/32 × 4 KiB | 8.65 / 9.89 | 5.76 / 6.20 | 6.77 / 7.65 | 22.0 / 34.7 |
| Encode | 192/128 × 4 KiB | 128 / 173 | 97.5 / 156 | 204 / 220 | 716 / 1,177 |
| Recover | 192/128 × 4 KiB | 192 / 217 | 172 / 203 | 205 / 220 | 721 / 1,163 |

## Shard erasure coding over GF(2^16)

`reed-solomon-simd` implements Leopard-RS; `reed-solomon-erasure` uses its
`galois_16` module.

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | `reed-solomon-simd` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 1.06 / 1.72 | 0.746 / 0.982 | 0.931 / 1.62 | 43.2 / 46.0 |
| Recover | 20/16 × 1 KiB | 1.00 / 1.68 | 0.769 / 1.04 | 136 / 246 | 45.2 / 43.2 |
| Encode | 40/32 × 4 KiB | 13.7 / 17.2 | 11.1 / 12.8 | 10.5 / 17.9 | 677 / 732 |
| Recover | 40/32 × 4 KiB | 13.5 / 16.8 | 11.2 / 13.2 | 183 / 325 | 751 / 683 |
| Encode | 256/128 × 4 KiB | 130 / 193 | 141 / 193 | 128 / 201 | - / - |
| Recover | 256/128 × 4 KiB | 333 / 444 | 266 / 410 | 458 / 835 | - / - |
| Encode | 2048/1024 × 1 KiB | 477 / 613 | 348 / 476 | 393 / 545 | - / - |
| Recover | 2048/1024 × 1 KiB | 771 / 1,114 | 876 / 1,196 | 2,000 / 2,135 | - / - |

## Matched tiers on the i5-1135G7: `simd512`

Same session, same host. `v3_gfni_crypto` is the default build; `v4x` is
`--all-features`. Competitor columns are from the `v4x` build run; their
`v3_gfni_crypto` run differs by at most a few percent.

| Field | Operation | Geometry | `grs-codec` parity / missing, `v3_gfni_crypto` (`µs`) | `grs-codec` parity / missing, `v4x` (`µs`) | Fastest competitor (`µs`) |
| --- | --- | --- | ---: | ---: | ---: |
| GF(2^8) | Encode | 20/16 × 1 KiB | 0.635 | 0.436 | 0.474 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 20/16 × 1 KiB | 0.673 | 0.468 | 0.542 (`reed-solomon-turbo`) |
| GF(2^8) | Encode | 40/32 × 4 KiB | 11.6 | 6.09 | 7.28 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 40/32 × 4 KiB | 11.7 | 6.20 | 7.65 (`reed-solomon-turbo`) |
| GF(2^8) | Encode | 192/128 × 4 KiB | 160 | 156 | 220 (`reed-solomon-turbo`) |
| GF(2^8) | Recover | 192/128 × 4 KiB | 351 | 203 | 220 (`reed-solomon-turbo`) |
| GF(2^16) | Encode | 20/16 × 1 KiB | 1.31 | 0.982 | 1.62 (`reed-solomon-simd`) |
| GF(2^16) | Recover | 20/16 × 1 KiB | 1.33 | 1.04 | 43.2 (`reed-solomon-erasure`) |
| GF(2^16) | Encode | 40/32 × 4 KiB | 21.9 | 12.8 | 17.9 (`reed-solomon-simd`) |
| GF(2^16) | Recover | 40/32 × 4 KiB | 21.2 | 13.2 | 325 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 256/128 × 4 KiB | 167 | 193 | 201 (`reed-solomon-simd`) |
| GF(2^16) | Recover | 256/128 × 4 KiB | 391 | 410 | 835 (`reed-solomon-simd`) |
| GF(2^16) | Encode | 2048/1024 × 1 KiB | 489 | 476 | 545 (`reed-solomon-simd`) |
| GF(2^16) | Recover | 2048/1024 × 1 KiB | 1,237 | 1,196 | 2,135 (`reed-solomon-simd`) |
| GF(2^8) | RS(255, 223), 8 errors | — | 16.0 | 15.9 | 69.4 (`reed-solomon`) |
| GF(2^8) | RS(255, 223), 16 errors | — | 20.4 | 20.3 | 77.5 (`reed-solomon`) |

## Unstable Cells

| Host | Cell | Note |
| --- | --- | --- |
| i7-12700K | GF(2^16) encode 256/128 × 4 KiB (`grs-codec`) | Bimodal across rounds; `full` measured below `parity` in this session. |
| i7-12700K | GF(2^16) recover 2048/1024 × 1 KiB (`grs-codec`) | Bimodal across rounds; `full` measured below `missing` in this session. |
| i7-12700K | GF(2^16) encode 40/32 × 4 KiB (`reed-solomon-simd`) | Varies across sessions on this host by more than the gap to `grs-codec`. |

## Caveats & Measurement Details

- `grs-codec` is not the fastest library in two i7-12700K GF(2^16) rows:
  40/32 × 4 KiB encode and 256/128 × 4 KiB encode, where `reed-solomon-simd`
  is faster than both `grs-codec` variants.
- On the i5-1135G7, the default build (`v3_gfni_crypto`) is slower than
  `reed-solomon-turbo` in GF(2^8) 20/16 and 40/32 encode and recovery and in
  192/128 recovery, and slower than `reed-solomon-simd` in GF(2^16) 40/32
  encode; the `simd512` build (`v4x`) is the fastest in every row on that host.
- In the RS(255, 223) panel, `key-equation-engine`'s narrow-sense
  Berlekamp–Massey decoder is faster than `grs-codec`'s general GRS decoder.
- `reed-solomon-erasure` is omitted from the wide geometries (GF(2^16)
  256/128 and 2048/1024): its encoding and recovery are quadratic in the shard
  count.
- Competitor crates choose their own SIMD paths at runtime independently of
  this crate's features.
- Every `grs-codec` shard route checks byte-identical output against its own
  encoding before timing; competitor setups encode and verify outside the
  timed region.
- Bench targets: `codec` (this crate's own scalar and shard operations) and
  `competitors` (the panels above). Competitors are dev-only and never part of
  the published dependency graph.
- Reproduce on a compute node under the exclusive benchmark lock, pinned to
  `ETALE_CORE`: `just bench save competitors` / `just bench compare
  competitors` (see `just bench help`) builds with `--all-features`, the
  `simd512` build; the default-feature rows come from `cargo bench --bench
  competitors` under the same lock and pinning.
