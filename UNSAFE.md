# `grs-codec` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root and
owns zero `unsafe`: architecture-specific kernels live upstream in `fgf`,
`gfm`, `butterfly-fft`, `poly-ring`, `structmat`, `linear-code`, and
`key-equation-engine`. The attribute covers `src/` and its in-module tests;
`tests/` and `benches/` contain no `unsafe` either.

The library package has no surviving `unsafe` residue. Any new `unsafe`
requires a per-item `#[allow(unsafe_code)]`, an adjacent `SINCE–THUS` safety
proof, and an entry here.

| Where | Why unsafe remains |
| --- | --- |
| — | None. |

`MIRI` is empty: the crate owns no `unsafe`, so `just validate miri` reports
and skips.

## Benchmark harness residue

The `benchmarks/native` competitor harness is a separate `publish = false`
development crate with its own workspace, outside the library package. Its
`src/lib.rs` denies `unsafe_code` at the crate root and confines every foreign
call to safe wrappers; `benches/native_competitors.rs` contains no `unsafe`.
Each item below carries a per-item `#[allow(unsafe_code)]` and an adjacent
`SINCE–THUS` proof.

| Where | Why unsafe remains |
| --- | --- |
| `benchmarks/native/src/lib.rs`: the two `unsafe extern "C"` blocks | Declarations of Intel ISA-L's erasure-code entry points and of the Go adapter's exports in `benchmarks/native/go/main.go`; each signature transcribes its C prototype. |
| `benchmarks/native/src/lib.rs`: `isal_tables`, `isal_invert`, `IsalEncoder::new` | ISA-L setup calls (`ec_init_tables`, `gf_invert_matrix`, `gf_gen_cauchy1_matrix`) over buffers the wrapper allocates with the exact sizes the ISA-L header documents and owns exclusively. |
| `benchmarks/native/src/lib.rs`: `IsalPointers::encode_data` | The one `ec_encode_data` call behind ISA-L encode and recovery. Pointer tables are rebuilt from fresh borrows on every call; shard counts, shard lengths, and table size are asserted; outputs are distinct `&mut` slices, and source and table pointers are only read. |
| `benchmarks/native/src/lib.rs`: `Klauspost::{new, encode, verify, reconstruct_data}`, `Drop for Klauspost`, `klauspost_cpu_options` | Calls into the klauspost/reedsolomon Go adapter. Shards are distinct `&mut` slices of one asserted length bound for one call only (the adapter clears its binding before returning, and checks reconstructed shards stay in the caller's buffers); the Go handle is owned uniquely and freed once in `Drop`. |

These bindings call foreign code that Miri cannot execute, so they have no
Miri target; the harness checks every arm's output byte for byte against the
original data before timing.
