# Benchmarks

## How to Read These Results

- One host (below); every value is a Criterion median from one session.
- Direction: lower time is better. Units are in the column headers.
- `-` means the library was not measured at that geometry.
- Shard geometry `n/k × size`: `k` source shards, `n - k` parity shards, each
  shard `size` bytes. Recovery erases the first `n - k` shards (all of them
  source shards) and reconstructs them from the remaining `k`.
- `grs-codec` columns: **full** writes every output shard (`encode_into`,
  `recover_shards_into`); **parity / missing** writes only the parity shards on
  encode (`encode_parity_into`-style contiguous output) and only the erased
  shards on recovery (`recover_missing_contiguous_into`). Competitors produce
  the shards their API requires (parity on encode, erased shards on recovery).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Alder Lake (x86-64-v3 + GFNI) | `v3_gfni_crypto` | Linux | 1.100.1 | `grs-codec` 0.1.0 development tree |

| Setting | Value |
| --- | --- |
| Execution | One pinned isolated core, exclusive benchmark lock, ASLR disabled |
| Build | `--all-features`, thin LTO, one codegen unit (`[profile.bench]`) |
| Aggregation | Criterion median per case; all cases from one session |
| Competitors | `key-equation-engine` 0.1.0, `gf256` 0.3, `reed-solomon` 0.2.1, `reed-solomon-turbo` 0.1.1, `reed-solomon-erasure` 6.0.0 (`simd-accel`), `reed-solomon-simd` 3.1.0 |

## Error correction: RS(255, 223) over GF(2^8)

Decode one 255-symbol received word carrying the stated number of symbol
errors (no erasures). `key-equation-engine` runs Berlekamp–Massey on the same
narrow-sense code; `grs-codec` runs its errors-only syndrome decoder on an
arbitrary-support GRS code.

| Errors | `key-equation-engine` BM (`µs`) | `grs-codec` (`µs`) | `gf256` `rs255w223` (`µs`) | `reed-solomon` (`µs`) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.47 | 7.45 | 51.6 | 41.8 |
| 16 | 5.46 | 9.75 | 57.0 | 47.2 |

## Shard erasure coding over GF(2^8)

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | `reed-solomon-turbo` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 0.673 | 0.348 | 0.381 | 1.40 |
| Recover | 20/16 × 1 KiB | 0.682 | 0.373 | 0.429 | 1.58 |
| Encode | 40/32 × 4 KiB | 8.67 | 5.97 | 6.73 | 21.6 |
| Recover | 40/32 × 4 KiB | 8.65 | 5.76 | 6.77 | 22.0 |
| Encode | 192/128 × 4 KiB | 128 | 97.5 | 204 | 716 |
| Recover | 192/128 × 4 KiB | 192 | 172 | 205 | 721 |

## Shard erasure coding over GF(2^16)

`reed-solomon-simd` implements Leopard-RS; `reed-solomon-erasure` uses its
`galois_16` module.

| Operation | Geometry | `grs-codec` full (`µs`) | `grs-codec` parity / missing (`µs`) | `reed-solomon-simd` (`µs`) | `reed-solomon-erasure` (`µs`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Encode | 20/16 × 1 KiB | 1.06 | 0.746 | 0.931 | 43.2 |
| Recover | 20/16 × 1 KiB | 1.00 | 0.769 | 136 | 45.2 |
| Encode | 40/32 × 4 KiB | 13.7 | 11.1 | 10.5 | 677 |
| Recover | 40/32 × 4 KiB | 13.5 | 11.2 | 183 | 751 |
| Encode | 256/128 × 4 KiB | 130 | 141 | 128 | - |
| Recover | 256/128 × 4 KiB | 333 | 266 | 458 | - |
| Encode | 2048/1024 × 1 KiB | 477 | 348 | 393 | - |
| Recover | 2048/1024 × 1 KiB | 771 | 876 | 2,000 | - |

## Unstable Cells

None recorded.

## Caveats & Measurement Details

- `grs-codec` is not the fastest library in two GF(2^16) rows: 40/32 × 4 KiB
  encode and 256/128 × 4 KiB encode, where `reed-solomon-simd` is faster than
  both `grs-codec` variants.
- In the RS(255, 223) panel, `key-equation-engine`'s narrow-sense
  Berlekamp–Massey decoder is faster than `grs-codec`'s general GRS decoder.
- `reed-solomon-erasure` is omitted from the wide geometries (GF(2^16)
  256/128 and 2048/1024): its encoding and recovery are quadratic in the shard
  count.
- Every `grs-codec` shard route checks byte-identical output against its own
  encoding before timing; competitor setups encode and verify outside the
  timed region.
- Bench targets: `codec` (this crate's own scalar and shard operations) and
  `competitors` (the panels above). Competitors are dev-only and never part of
  the published dependency graph.
- Reproduce on a compute node under the exclusive benchmark lock, pinned to
  `ETALE_CORE`: `just bench save competitors` / `just bench compare
  competitors` (see `just bench help`).
