//! Fail-closed backend tier verification for forced-tier and Intel SDE coverage
//! runs. When `GRS_CODEC_REQUIRE_TIER` is set, asserts that `fgf` actually
//! resolved the requested tier for the field presentations this crate's codecs
//! and shard routes run over, rather than silently downgrading.

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::binary::{Polynomial as BinaryPoly, RS, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::Goldilocks;
    use fgf::{Backend, FiniteField};

    type Gf8 = FiniteField<2, 8, BinaryPoly<RS>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    let Ok(requested) = std::env::var("GRS_CODEC_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown GRS_CODEC_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8>(),
        tier,
        "Gf8 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf16>(),
        tier,
        "Gf16 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf16>().name()
    );
    let expected_prime = match tier {
        Backend::V3GfniCrypto => Backend::V3,
        other => other,
    };
    assert_eq!(
        fgf::backend_for::<Goldilocks>(),
        expected_prime,
        "Goldilocks resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Goldilocks>().name(),
        expected_prime.name()
    );
}
