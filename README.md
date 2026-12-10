> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things can break. Audit the code yourself, or with
> your own agent before using.

# grs-codec

Generalized Reed–Solomon (GRS) codes on the projective line over `fgf` fields, with ordered finite/projective evaluation points and nonzero column multipliers. Affine supports have length at most `q`; adding the point at infinity permits length `q + 1`, where infinity evaluates the coefficient at the fixed degree `k - 1` (including when that coefficient is zero).

Within the `etale` ecosystem, `grs-codec` is both a standalone RS/GRS codec and the **genus-0 variant that feeds into `ag-codes`**. Algebraic Geometry codes over the projective line (`C_L(D, G)` / `C_Ω(D, G)` at genus 0) adapt `grs-codec` directly, keeping `grs-codec` free of function-field or positive-genus curve dependencies.

The codec supports coefficient and arbitrary-information-set systematic encoding/extraction, prepared erasure recovery, bounded-distance errors-and-erasures decoding, scaled-Cauchy and explicit cyclic/check-weight constructions, and family-preserving code operations (`dual`, `puncture`, `shorten`, `permute`). It is not a streaming protocol or a named-standard compatibility promise.

## Example

```rust
use fgf::{Elem, FiniteField};
use grs_codec::code::GrsCode;
use linear_code::{code::Encoder, decode::UniqueDecoder};

type F = FiniteField<7, 1>;
let code = GrsCode::<F>::indexed(8, 3, true);
let encoder = code.coefficient_encoder();
let mut workspace = code.workspace()?;
let mut sent = vec![Elem::<F>::ZERO; 8];
encoder.encode_into(&[Elem::<F>::ONE; 3], &mut sent, &mut workspace)?;
let mut received = sent.clone();
received[0] += Elem::<F>::ONE;
received[7] += Elem::<F>::ONE;
let mut decoded = vec![Elem::<F>::ZERO; 8];
code.decode_into(&received, &[2], &mut decoded, &mut workspace)?;
assert_eq!(decoded, sent);
# Ok::<(), grs_codec::error::Error>(())
```

## Modules

Each exported item has one canonical path through one of six facade modules; there are no root re-exports.

| Module | Contents |
| --- | --- |
| `code` | `ProjectivePoint`, `GrsCode` constructors (`new`, `ordinary`, `indexed`, `cyclic`, `consecutive_checks`, `from_cauchy`), operations (`dual`, `puncture`, `shorten`, `permute`), and `to_dense` (behind `matrix`) |
| `encode` | `Workspace`, `CoefficientEncoder`, `SystematicEncoder`, and `Membership` implementation |
| `recover` | `RecoveryPlan`, `RecoveryReport`, and `ErasureDecoder` implementation |
| `decode` | `DecodeReport` and `UniqueDecoder` implementation |
| `batch` | `ShardEncoder`, `BatchWorkspace`, `ColumnStatus`, `ShardRecoveryReport`, and independent-column shard recovery/decoding |
| `error` | `Error` taxonomy for construction, data, and allocation outcomes |

## Guarantees

For `e` erroneous non-erased symbols and `s` erasures, the transmitted codeword is recovered when `2e + s <= n - k`. Outside this bound the decoder can fail or miscorrect. Every successful result is a codeword within the declared radius of the original non-erased observations. Scalar output is unchanged on failure. Erasure recovery assumes surviving symbols are correct; optional surplus checking detects inconsistency, not arbitrary corruption. Errors-only decoding of codes without a point at infinity, whose support leaves at least one field element free, uses syndrome decoding; every other case uses the Gao decoder. Both return the same results.

Codewords and messages are different: coefficient messages are exactly `k` low-degree-first coefficients; systematic messages are the codeword symbols at an ordered information set. Code operations report changed coordinate/dimension representations, not a preserved old message map.

## Shards

`batch::ShardEncoder` explicitly prepares a quadratic coefficient map for repeated buffer encoding through `fgf` gather kernels. Scalar encoders do not require that storage. Recovery plans and `batch::BatchWorkspace` support repeated independent-column recovery/decoding. Emitted lanes are canonical; input aliases are accepted by their field's decoding convention. Inputs are immutable and mutable outputs must be disjoint. Shard decoding reports a `ColumnStatus` per column, distinguishing success, data failure, and unprocessed columns after a resource error. Shard recovery returns one `ShardRecoveryReport`; with surplus checking, rejected columns keep their prior output and are listed by `BatchWorkspace::recovery_failed_columns`.

For binary fields, `ShardEncoder::new_binary` and `BatchWorkspace::new_binary` may evaluate parity and recover erasures through additive-FFT schedules (`butterfly-fft`). This applies when the code has the `GrsCode::indexed` support without infinity and, for encoding, a systematic message map on coordinates `0..k`. The schedule is used only where it is estimated to be cheaper than the dense matrix. Output bytes and surplus verdicts are identical on either route; `ShardEncoder::uses_additive_fft` and `BatchWorkspace::uses_additive_recovery` report which route is taken.

## Features

- `std` (default-on): forwards to the lower algebra owners.
- `simd` (default-on): implies `std` and forwards to lower owners; this crate owns no SIMD kernels or dispatch tables.
- `matrix` (default-off): enables `GrsCode::to_dense` conversion via `linear-code/matrix` and `gfm`.

`--no-default-features` provides the complete scalar codec with `no_std` plus `alloc`. Allocation-free execution is not claimed. List/soft decoding integrations, collaborative interleaving, positive-genus AG codes (handled by `ag-codes`), and packet/streaming state are outside this crate.

## License

MIT; see [`LICENSE`](LICENSE).
