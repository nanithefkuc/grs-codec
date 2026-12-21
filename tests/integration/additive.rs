//! Additive-FFT shard routes and the syndrome decoder agree with the dense
//! matrix and Gao reference paths on every byte and verdict.
use fgf::{
    Elem, FieldBuffer, FieldElem, FiniteField,
    binary::{BinaryField, Polynomial, RS, Rijndael16},
    extension::Extension,
};
use grs_codec::{
    batch::{BatchWorkspace, ColumnStatus, ShardEncoder},
    code::{GrsCode, ProjectivePoint},
    decode::DecodeReport,
    error::Error,
};
use linear_code::{code::Encoder, decode::UniqueDecoder};

type Gf256 = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

/// Deterministic byte stream (64-bit LCG, high byte).
fn bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as u8
        })
        .collect()
}

fn encode_both<F: BinaryField + FieldBuffer>(
    k: usize,
    parity: usize,
    shard: usize,
) -> Vec<Vec<u8>> {
    let n = k + parity;
    let code = GrsCode::<F>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let systematic = code.systematic(&info).unwrap();
    let dense = ShardEncoder::new(&systematic).unwrap();
    let additive = ShardEncoder::new_binary(&systematic).unwrap();
    assert!(
        additive.uses_additive_fft(),
        "({k}, {parity}) should take the additive schedule"
    );
    assert!(!dense.uses_additive_fft());
    let sources: Vec<Vec<u8>> = (0..k).map(|r| bytes(r as u64, shard)).collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    let mut expected = vec![vec![0u8; shard]; n];
    dense.encode_into(
        &refs,
        &mut expected
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    let mut full = vec![vec![0xA5u8; shard]; n];
    additive.encode_into(
        &refs,
        &mut full.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
    );
    assert_eq!(full, expected, "encode_into ({k}, {parity}, {shard})");

    let mut parities = vec![vec![0x5Au8; shard]; parity];
    additive.encode_parity_into(
        &refs,
        &mut parities
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    assert_eq!(parities, expected[k..], "encode_parity_into");

    let mut slab = vec![0x3Cu8; parity * shard];
    additive.encode_parity_contiguous_into(&refs, &mut slab);
    assert_eq!(
        slab,
        expected[k..].concat(),
        "encode_parity_contiguous_into"
    );
    expected
}

#[test]
fn additive_encoding_matches_dense_matrix() {
    // One information coset, several data cosets, partial final parity coset,
    // column tiling beyond the stack scratch, and both binary byte widths.
    encode_both::<Gf256>(64, 192, 1000);
    encode_both::<Gf256>(128, 128, 4096);
    encode_both::<Gf256>(128, 100, 3000);
    encode_both::<Gf256>(96, 96, 512);
    encode_both::<Gf16>(64, 16, 4096);
    encode_both::<Gf16>(128, 128, 6002);
    encode_both::<Gf16>(512, 300, 256);
}

#[test]
fn additive_encoding_declines_other_message_maps_and_supports() {
    let code = GrsCode::<Gf16>::indexed(160, 128, false);
    let coefficient = code.coefficient_encoder();
    assert!(
        !ShardEncoder::new_binary(&coefficient)
            .unwrap()
            .uses_additive_fft()
    );
    let shuffled: Vec<usize> = (0..128).rev().collect();
    let systematic = code.systematic(&shuffled).unwrap();
    assert!(
        !ShardEncoder::new_binary(&systematic)
            .unwrap()
            .uses_additive_fft()
    );
    let extended = GrsCode::<Gf16>::indexed(160, 128, true);
    let info: Vec<usize> = (0..128).collect();
    let systematic = extended.systematic(&info).unwrap();
    assert!(
        !ShardEncoder::new_binary(&systematic)
            .unwrap()
            .uses_additive_fft()
    );
    let small = GrsCode::<Gf16>::indexed(20, 16, false);
    let info: Vec<usize> = (0..16).collect();
    let systematic = small.systematic(&info).unwrap();
    assert!(
        !ShardEncoder::new_binary(&systematic)
            .unwrap()
            .uses_additive_fft()
    );
}

fn recover_both<F: BinaryField + FieldBuffer>(
    k: usize,
    parity: usize,
    shard: usize,
    erased: &[usize],
) {
    let n = k + parity;
    let code = GrsCode::<F>::indexed(n, k, false);
    let encoded = encode_both::<F>(k, parity, shard);
    let mut damaged = encoded.clone();
    for &e in erased {
        damaged[e] = bytes(1000 + e as u64, shard);
    }
    let received: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    for check in [false, true] {
        let plan = code.recovery_plan(erased, check).unwrap();
        let mut dense_ws = BatchWorkspace::new(&code).unwrap();
        let mut additive_ws = BatchWorkspace::new_binary(&code).unwrap();

        let mut out = vec![vec![0xEEu8; shard]; n];
        let report = plan
            .recover_shards_into(
                &received,
                &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
                &mut additive_ws,
            )
            .unwrap();
        assert!(
            additive_ws.uses_additive_recovery(),
            "({k}, {parity}) additive route"
        );
        assert_eq!(report.failed_columns, 0);
        assert_eq!(out, encoded, "recover_shards_into check={check}");

        let mut slab = vec![0x11u8; erased.len() * shard];
        plan.recover_missing_contiguous_into(&received, &mut slab, &mut additive_ws)
            .unwrap();
        let mut sorted = erased.to_vec();
        sorted.sort_unstable();
        let expected: Vec<u8> = sorted.iter().flat_map(|&e| encoded[e].clone()).collect();
        assert_eq!(
            slab, expected,
            "recover_missing_contiguous_into check={check}"
        );

        plan.recover_missing_contiguous_into(&received, &mut slab, &mut dense_ws)
            .unwrap();
        assert!(!dense_ws.uses_additive_recovery());
        assert_eq!(slab, expected);
    }
}

#[test]
fn additive_recovery_matches_dense_matrix() {
    // Unused power-of-two padding (n < N), erasures over information and
    // parity rows, and column tiling.
    let spread: Vec<usize> = (0..128).map(|i| (i * 37) % 256).collect();
    recover_both::<Gf16>(128, 128, 2050, &spread);
    let mixed: Vec<usize> = (0..90).map(|i| (i * 7 + 3) % 200).collect();
    recover_both::<Gf16>(100, 100, 778, &mixed);
}

#[test]
fn additive_recovery_rejects_inconsistent_columns_like_dense() {
    let (k, parity, shard) = (128usize, 128usize, 64usize);
    let n = k + parity;
    let code = GrsCode::<Gf16>::indexed(n, k, false);
    let encoded = encode_both::<Gf16>(k, parity, shard);
    let erased: Vec<usize> = (0..100).map(|i| i * 2).collect();
    let mut damaged = encoded.clone();
    // Corrupt one surviving lane: column 5 has no consistent codeword.
    damaged[201][10] ^= 0x40;
    let received: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    let plan = code.recovery_plan(&erased, true).unwrap();
    let mut outputs = Vec::new();
    for mut workspace in [
        BatchWorkspace::new(&code).unwrap(),
        BatchWorkspace::new_binary(&code).unwrap(),
    ] {
        let mut out = vec![vec![0xEEu8; shard]; n];
        let report = plan
            .recover_shards_into(
                &received,
                &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
                &mut workspace,
            )
            .unwrap();
        assert_eq!(report.failed_columns, 1);
        assert_eq!(workspace.recovery_failed_columns().collect::<Vec<_>>(), [5]);
        let mut slab = vec![0x11u8; erased.len() * shard];
        let report = plan
            .recover_missing_contiguous_into(&received, &mut slab, &mut workspace)
            .unwrap();
        assert_eq!(report.failed_columns, 1);
        outputs.push((out, slab));
    }
    assert_eq!(outputs[0], outputs[1]);
    let (out, _) = &outputs[1];
    assert!(out.iter().all(|row| row[10..12] == [0xEE, 0xEE]));
}

fn codeword<F: FieldBuffer>(code: &GrsCode<F>) -> Vec<Elem<F>> {
    let encoder = code.coefficient_encoder();
    let mut ws = encoder.encoder_workspace().unwrap();
    let message: Vec<Elem<F>> = (0..linear_code::code::Dimension::dimension(code))
        .map(|i| Elem::<F>::from_index(((i * 7 + 3) as u128) % F::ORDER).unwrap())
        .collect();
    let mut word = vec![Elem::<F>::ZERO; code.points().len()];
    encoder.encode_into(&message, &mut word, &mut ws).unwrap();
    word
}

#[test]
fn syndrome_decoding_corrects_full_radius_including_point_zero() {
    let code = GrsCode::<Gf256>::indexed(255, 223, false);
    let clean = codeword(&code);
    let mut ws = code.workspace().unwrap();
    let mut out = vec![Elem::<Gf256>::ZERO; 255];
    for errors in [1usize, 2, 8, 16] {
        let mut received = clean.clone();
        for e in 0..errors {
            // Position 0 is the support point zero.
            received[(e * 15) % 255] += Elem::<Gf256>::from_raw((e as u8) + 1);
        }
        let report = code.decode_into(&received, &[], &mut out, &mut ws).unwrap();
        assert_eq!(out, clean, "{errors} errors");
        assert_eq!(report.errors, errors);
    }
    let report = code.decode_into(&clean, &[], &mut out, &mut ws).unwrap();
    assert_eq!((report.errors, out == clean), (0, true));
}

#[test]
fn syndrome_decoding_beyond_radius_fails_or_stays_within_it() {
    let code = GrsCode::<Gf256>::indexed(255, 223, false);
    let clean = codeword(&code);
    let mut ws = code.workspace().unwrap();
    for errors in [17usize, 20, 32] {
        let mut received = clean.clone();
        for e in 0..errors {
            received[(e * 7 + 1) % 255] += Elem::<Gf256>::from_raw(0x5A);
        }
        let mut out = vec![Elem::<Gf256>::ONE; 255];
        let sentinel = out.clone();
        match code.decode_into(&received, &[], &mut out, &mut ws) {
            Err(Error::Undecodable) => assert_eq!(out, sentinel),
            Ok(report) => {
                let distance = out.iter().zip(&received).filter(|(a, b)| a != b).count();
                assert!(report.errors <= 16 && distance == report.errors);
                let mut check = vec![Elem::<Gf256>::ZERO; 255];
                code.decode_into(&out, &[], &mut check, &mut ws).unwrap();
                assert_eq!(check, out, "miscorrection must still be a codeword");
            }
            Err(other) => panic!("unexpected error {other:?}"),
        }
    }
}

#[test]
fn syndrome_and_gao_decoders_agree_on_scaled_prime_codes() {
    type F = fgf::prime::Goldilocks;
    let points: Vec<_> = (0..40u128)
        .map(|i| {
            grs_codec::code::ProjectivePoint::Finite(Elem::<F>::from_index(i * i + 3).unwrap())
        })
        .collect();
    let scales: Vec<_> = (0..40u128)
        .map(|i| Elem::<F>::from_index(2 * i + 1).unwrap())
        .collect();
    let code = GrsCode::<F>::new(points, scales, 24).unwrap();
    let clean = codeword(&code);
    let mut ws = code.workspace().unwrap();
    let mut received = clean.clone();
    for e in [0usize, 9, 17, 23, 31, 38, 39, 5] {
        received[e] += Elem::<F>::from_index(e as u128 + 11).unwrap();
    }
    let mut out = vec![Elem::<F>::ZERO; 40];
    let report = code.decode_into(&received, &[], &mut out, &mut ws).unwrap();
    assert_eq!((report.errors, &out), (8, &clean));
    // The erasure path still runs Gao and agrees.
    let report = code
        .decode_into(&received, &[39], &mut out, &mut ws)
        .unwrap();
    assert_eq!((report.errors, report.erasures, &out), (7, 1, &clean));
}

#[test]
fn dense_shard_routes_handle_more_parity_rows_than_a_tile_holds() {
    // Each parity row of one column no longer fits a per-row slice of the
    // widest stack tile, so encoding and the clean-column screen go row by row.
    let (k, parity) = (16usize, 16_400usize);
    let n = k + parity;
    let code = GrsCode::<Gf16>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let systematic = code.systematic(&info).unwrap();
    let dense = ShardEncoder::new(&systematic).unwrap();
    let sources: Vec<Vec<u8>> = (0..k).map(|r| bytes(r as u64, 2)).collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut shards = vec![vec![0u8; 2]; n];
    dense.encode_into(
        &refs,
        &mut shards.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
    );

    let message: Vec<Elem<Gf16>> = sources.iter().map(|row| Gf16::decode(row)).collect();
    let mut expected = vec![Elem::<Gf16>::ZERO; n];
    let mut ws = systematic.encoder_workspace().unwrap();
    systematic
        .encode_into(&message, &mut expected, &mut ws)
        .unwrap();
    assert!(
        shards
            .iter()
            .zip(&expected)
            .all(|(row, symbol)| Gf16::decode(row) == *symbol)
    );

    let received: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![0u8; 2]; n];
    let mut statuses = [ColumnStatus::NotProcessed];
    let mut batch = BatchWorkspace::new(&code).unwrap();
    code.decode_shards_into(
        &received,
        &[],
        &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut statuses,
        &mut batch,
    )
    .unwrap();
    assert_eq!(
        statuses,
        [ColumnStatus::Decoded(DecodeReport {
            errors: 0,
            erasures: 0
        })]
    );
    assert_eq!(out, shards);

    // One corrupted parity symbol fails the screen and is corrected.
    let mut damaged = shards.clone();
    damaged[k + 20][0] ^= 0x5A;
    let received: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![0u8; 2]; n];
    code.decode_shards_into(
        &received,
        &[],
        &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut statuses,
        &mut batch,
    )
    .unwrap();
    assert_eq!(
        statuses,
        [ColumnStatus::Decoded(DecodeReport {
            errors: 1,
            erasures: 0
        })]
    );
    assert_eq!(out, shards);
}

#[test]
fn additive_recovery_declines_and_dense_route_recovers() {
    let shard = 64;
    let recover = |code: &GrsCode<Gf16>, erased: &[usize]| {
        let k = linear_code::code::Dimension::dimension(code);
        let n = code.points().len();
        let info: Vec<usize> = (0..n).filter(|i| !erased.contains(i)).take(k).collect();
        let systematic = code.systematic(&info).unwrap();
        let encoder = ShardEncoder::new(&systematic).unwrap();
        let sources: Vec<Vec<u8>> = (0..k).map(|r| bytes(r as u64 + 77, shard)).collect();
        let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
        let mut encoded = vec![vec![0u8; shard]; n];
        encoder.encode_into(
            &refs,
            &mut encoded
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
        );
        let mut damaged = encoded.clone();
        for &e in erased {
            damaged[e].fill(0xFF);
        }
        let received: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
        let plan = code.recovery_plan(erased, false).unwrap();
        let mut ws = BatchWorkspace::new_binary(code).unwrap();
        let mut out = vec![vec![0u8; shard]; n];
        plan.recover_shards_into(
            &received,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
        assert!(!ws.uses_additive_recovery());
        assert_eq!(out, encoded);
    };
    // A single erasure costs less through the dense matrix.
    recover(&GrsCode::<Gf16>::indexed(256, 128, false), &[3]);
    // The transform domain would exceed the recovery bound.
    recover(&GrsCode::<Gf16>::indexed(5000, 16, false), &[0, 1, 4999]);
    // Points out of bit-prefix order have no transform schedule.
    let points: Vec<_> = (0..64u128)
        .rev()
        .map(|i| ProjectivePoint::Finite(Elem::<Gf16>::from_index(i).unwrap()))
        .collect();
    recover(&GrsCode::<Gf16>::ordinary(points, 32).unwrap(), &[0, 9, 33]);
}

#[test]
fn wide_dense_shard_routes_exceeding_source_stack_window_match_scalar() {
    // Exercises multi-chunk `ChunkedMatrix` and `eval_gather_row` paths with
    // k > 256 so every dense encode, screen, recover, and surplus-rejection
    // fallback path runs across multiple source chunks.
    let (k, parity, shard) = (260usize, 70usize, 4usize);
    let n = k + parity;
    let code = GrsCode::<Gf16>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let systematic = code.systematic(&info).unwrap();
    let encoder = ShardEncoder::new(&systematic).unwrap();
    let sources: Vec<Vec<u8>> = (0..k).map(|r| bytes(r as u64 + 3, shard)).collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    let mut encoded = vec![vec![0u8; shard]; n];
    encoder.encode_into(
        &refs,
        &mut encoded
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    let mut parities = vec![vec![0u8; shard]; parity];
    encoder.encode_parity_into(
        &refs,
        &mut parities
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    assert_eq!(parities, encoded[k..]);
    let mut parity_slab = vec![0u8; parity * shard];
    encoder.encode_parity_contiguous_into(&refs, &mut parity_slab);
    assert_eq!(parity_slab, encoded[k..].concat());

    // Verify clean-column screen passes on column 0 and column 1.
    let received: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let mut decoded = vec![vec![0u8; shard]; n];
    let mut statuses = [ColumnStatus::NotProcessed; 2];
    let mut ws = BatchWorkspace::new(&code).unwrap();
    code.decode_shards_into(
        &received,
        &[],
        &mut decoded
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
        &mut statuses,
        &mut ws,
    )
    .unwrap();
    assert_eq!(decoded, encoded);
    assert_eq!(
        statuses,
        [ColumnStatus::Decoded(DecodeReport {
            errors: 0,
            erasures: 0,
        }); 2]
    );

    // Dense recovery (checked and unchecked) plus surplus rejection fallback.
    let erased = [0usize, 130, 265];
    let plan = code.recovery_plan(&erased, true).unwrap();
    let mut damaged = encoded.clone();
    for &e in &erased {
        damaged[e].fill(0xEE);
    }
    let recv_clean: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![0xAAu8; shard]; n];
    let report = plan
        .recover_shards_into(
            &recv_clean,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!(report.failed_columns, 0);
    assert_eq!(out, encoded);

    let mut missing_slab = vec![0xAAu8; erased.len() * shard];
    let report = plan
        .recover_missing_contiguous_into(&recv_clean, &mut missing_slab, &mut ws)
        .unwrap();
    assert_eq!(report.failed_columns, 0);
    let expected_missing: Vec<u8> = erased.iter().flat_map(|&e| encoded[e].clone()).collect();
    assert_eq!(missing_slab, expected_missing);

    // Corrupt a non-erased surplus row in column 1 only to trigger multi-chunk fallback.
    damaged[k + 6][2] ^= 0x55;
    let recv_bad: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    let mut out_bad = vec![vec![0xAAu8; shard]; n];
    let report = plan
        .recover_shards_into(
            &recv_bad,
            &mut out_bad
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!(report.failed_columns, 1);
    assert_eq!(ws.recovery_failed_columns().collect::<Vec<_>>(), [1]);
    for (row, exp) in out_bad.iter().zip(&encoded) {
        assert_eq!(&row[..2], &exp[..2]);
        assert_eq!(&row[2..], &[0xAA, 0xAA]);
    }
    let mut slab_bad = vec![0xAAu8; erased.len() * shard];
    let report = plan
        .recover_missing_contiguous_into(&recv_bad, &mut slab_bad, &mut ws)
        .unwrap();
    assert_eq!(report.failed_columns, 1);
    for (idx, &e) in erased.iter().enumerate() {
        let base = idx * shard;
        assert_eq!(&slab_bad[base..base + 2], &encoded[e][..2]);
        assert_eq!(&slab_bad[base + 2..base + 4], &[0xAA, 0xAA]);
    }

    // Recover 68 erased rows (> 64) with k > 256 to hit multi-chunk tiled recovery.
    let wide_erased: Vec<usize> = (0..68).collect();
    let wide_plan = code.recovery_plan(&wide_erased, false).unwrap();
    let mut wide_damaged = encoded.clone();
    for &e in &wide_erased {
        wide_damaged[e].fill(0xEE);
    }
    let wide_recv: Vec<&[u8]> = wide_damaged.iter().map(Vec::as_slice).collect();
    let mut wide_out = vec![vec![0xAAu8; shard]; n];
    wide_plan
        .recover_shards_into(
            &wide_recv,
            &mut wide_out
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!(wide_out, encoded);
}

#[test]
fn syndrome_decoding_odd_char_multiple_of_p_and_miscorrection_rejection() {
    // Exhaustive-style checks across odd-characteristic prime fields plus a
    // wider code exercising odd-characteristic formal derivatives and
    // beyond-radius rejection without scalar syndrome re-verification.
    type F11 = FiniteField<11, 1>;
    let code = GrsCode::<F11>::indexed(10, 4, false); // redundancy = 6, radius = 3
    let clean = codeword(&code);
    let mut ws = code.workspace().unwrap();
    let mut out = vec![Elem::<F11>::ZERO; 10];
    for errors in 1..=3usize {
        let mut received = clean.clone();
        for e in 0..errors {
            received[e * 3] += Elem::<F11>::from_index((e as u128) + 2).unwrap();
        }
        let report = code.decode_into(&received, &[], &mut out, &mut ws).unwrap();
        assert_eq!((report.errors, &out), (errors, &clean));
    }
    // Many corrupted words outside radius 3 must either fail cleanly leaving
    // `out` untouched or return a valid codeword within distance <= 3.
    let mut state = 0x1234_5678_9ABC_DEF1u64;
    let mut rejected = 0usize;
    for _ in 0..2000 {
        let mut received = clean.clone();
        for slot in &mut received {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *slot = Elem::<F11>::from_index(((state >> 32) as u128) % 11).unwrap();
        }
        let sentinel = vec![Elem::<F11>::from_index(9).unwrap(); 10];
        let mut attempt = sentinel.clone();
        match code.decode_into(&received, &[], &mut attempt, &mut ws) {
            Err(Error::Undecodable) => {
                assert_eq!(attempt, sentinel);
                rejected += 1;
            }
            Ok(report) => {
                let dist = attempt
                    .iter()
                    .zip(&received)
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(dist <= 3 && report.errors <= 3);
                // Re-check membership directly with Gao (erasing nothing? No,
                // use `linear_code::code::Membership::contains`).
                assert!(
                    linear_code::code::Membership::contains(&code, &attempt, &mut ws).unwrap(),
                    "decoded output must be a codeword"
                );
            }
            Err(other) => panic!("unexpected error {other:?}"),
        }
    }
    assert!(rejected > 0, "expected undecodable random words");

    // Also test a small GF(2^8) code heavily with random received words to
    // verify exact miscorrection rejection in characteristic 2.
    let bin = GrsCode::<Gf256>::indexed(20, 12, false); // redundancy = 8, radius = 4
    let bin_clean = codeword(&bin);
    let mut bin_ws = bin.workspace().unwrap();
    let mut bin_rejected = 0usize;
    for _ in 0..2000 {
        let mut received = bin_clean.clone();
        for slot in &mut received {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *slot = Elem::<Gf256>::from_raw((state >> 56) as u8);
        }
        let sentinel = vec![Elem::<Gf256>::from_raw(0xCC); 20];
        let mut attempt = sentinel.clone();
        match bin.decode_into(&received, &[], &mut attempt, &mut bin_ws) {
            Err(Error::Undecodable) => {
                assert_eq!(attempt, sentinel);
                bin_rejected += 1;
            }
            Ok(report) => {
                let dist = attempt
                    .iter()
                    .zip(&received)
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(dist <= 4 && report.errors <= 4);
                assert!(
                    linear_code::code::Membership::contains(&bin, &attempt, &mut bin_ws).unwrap(),
                    "decoded binary output must be a codeword"
                );
            }
            Err(other) => panic!("unexpected error {other:?}"),
        }
    }
    assert!(bin_rejected > 0, "expected undecodable random binary words");

    // Odd-characteristic case with a single error at position 0 and full
    // radius (6 errors) where deg(Λ) = 6 over GF(3^?): use GF(13) with
    // redundancy 10 (radius 5) to exercise multi-term odd-char derivative.
    type F13 = FiniteField<13, 1>;
    let code13 = GrsCode::<F13>::indexed(12, 2, false);
    let clean13 = codeword(&code13);
    let mut ws13 = code13.workspace().unwrap();
    let mut received13 = clean13.clone();
    for (idx, pos) in [0usize, 2, 5, 7, 11].into_iter().enumerate() {
        received13[pos] += Elem::<F13>::from_index(idx as u128 + 1).unwrap();
    }
    let mut out13 = vec![Elem::<F13>::ZERO; 12];
    let report13 = code13
        .decode_into(&received13, &[], &mut out13, &mut ws13)
        .unwrap();
    assert_eq!((report13.errors, out13), (5, clean13));
}
