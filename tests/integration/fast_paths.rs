//! Regression tests for codec fast paths in `additive`, `batch`, `encode`,
//! `recover`, and `syndrome`: complete-coset shifted additive recovery (prefix,
//! non-prefix, multi-target, partial target coset, shuffled order, checked and
//! unchecked), non-contiguous wide dense shard encoding, 64-byte padded
//! syndrome/Chien buffers, lane-parallel Forney evaluation across both
//! characteristic 2 and odd characteristic, and bounded prepared parity maps.
use fgf::{
    Elem, FieldBuffer, FieldElem, FiniteField,
    binary::{BinaryField, Polynomial, RS, Rijndael16},
    extension::Extension,
    prime::{Goldilocks, Mersenne31},
};
use grs_codec::{
    batch::{BatchWorkspace, ColumnStatus, ShardEncoder},
    code::{GrsCode, ProjectivePoint},
    error::Error,
};
use linear_code::{code::Encoder, decode::UniqueDecoder};

type Gf256 = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf251 = FiniteField<251, 1>;
type Gf65521 = FiniteField<65521, 1>;

fn det_bytes(seed: u64, len: usize) -> Vec<u8> {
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

fn verify_shard_recovery<F: BinaryField + FieldBuffer>(
    n: usize,
    k: usize,
    shard: usize,
    erased: &[usize],
    check_surplus: bool,
    expect_additive: bool,
) {
    let code = GrsCode::<F>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let sys = code.systematic(&info).unwrap();
    let enc = ShardEncoder::new_binary(&sys).unwrap();
    let sources: Vec<Vec<u8>> = (0..k).map(|r| det_bytes(r as u64 + 1, shard)).collect();
    let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut expected = vec![vec![0u8; shard]; n];
    enc.encode_into(
        &src_refs,
        &mut expected
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );

    let mut damaged = expected.clone();
    for &e in erased {
        damaged[e].fill(0xEE);
    }
    let recv_refs: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();

    let plan = code.recovery_plan(erased, check_surplus).unwrap();
    let mut add_ws = BatchWorkspace::new_binary(&code).unwrap();
    let mut dense_ws = BatchWorkspace::new(&code).unwrap();

    let mut out_add = vec![vec![0xA5u8; shard]; n];
    let rep_add = plan
        .recover_shards_into(
            &recv_refs,
            &mut out_add
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
            &mut add_ws,
        )
        .unwrap();
    assert_eq!(add_ws.uses_additive_recovery(), expect_additive);
    assert_eq!(rep_add.failed_columns, 0);
    assert_eq!(rep_add.filled, erased.len());
    assert_eq!(out_add, expected);

    let mut out_dense = vec![vec![0x5Au8; shard]; n];
    plan.recover_shards_into(
        &recv_refs,
        &mut out_dense
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
        &mut dense_ws,
    )
    .unwrap();
    assert_eq!(out_dense, expected);

    // Also test contiguous missing slab in ascending coordinate order.
    let mut sorted_erased = erased.to_vec();
    sorted_erased.sort_unstable();
    let mut slab_add = vec![0x33u8; erased.len() * shard];
    let rep_slab = plan
        .recover_missing_contiguous_into(&recv_refs, &mut slab_add, &mut add_ws)
        .unwrap();
    assert_eq!(rep_slab.failed_columns, 0);
    for (idx, &e) in sorted_erased.iter().enumerate() {
        assert_eq!(&slab_add[idx * shard..(idx + 1) * shard], &expected[e][..]);
    }
}

#[test]
fn shifted_coset_recovery_prefix_nonprefix_partial_and_scattered() {
    // Prefix complete coset: GF8 192/128 erasing 0..64 (shuffled order).
    let prefix_rev: Vec<usize> = (0..64).rev().collect();
    verify_shard_recovery::<Gf256>(192, 128, 1024, &prefix_rev, false, true);
    verify_shard_recovery::<Gf256>(192, 128, 1024, &prefix_rev, true, true);

    // Single surviving coset reconstructing multiple target cosets: GF8 192/64 erasing 0..128.
    let multi_target: Vec<usize> = (0..128).collect();
    verify_shard_recovery::<Gf256>(192, 64, 512, &multi_target, false, true);

    // Non-prefix middle complete coset: GF8 192/128 erasing 64..128.
    let middle: Vec<usize> = (64..128).collect();
    verify_shard_recovery::<Gf256>(192, 128, 512, &middle, true, true);

    // Suffix complete coset: GF8 192/128 erasing 128..192.
    let suffix: Vec<usize> = (128..192).collect();
    verify_shard_recovery::<Gf256>(192, 128, 512, &suffix, false, true);

    // Complete final target coset with exact k survivors: GF8 160/128 erasing 128..160.
    let complete_final_target: Vec<usize> = (128..160).collect();
    verify_shard_recovery::<Gf256>(160, 128, 512, &complete_final_target, true, true);

    // Genuinely partial final target coset (exercises forward_bytes_selected): GF8 159/128.
    let partial_final_target: Vec<usize> = (128..159).collect();
    verify_shard_recovery::<Gf256>(159, 128, 512, &partial_final_target, true, true);

    // Balanced GF16 256/128: single source coset, single target coset.
    let gf16_prefix: Vec<usize> = (0..128).collect();
    verify_shard_recovery::<Gf16>(256, 128, 256, &gf16_prefix, false, true);
    let gf16_suffix: Vec<usize> = (128..256).rev().collect();
    verify_shard_recovery::<Gf16>(256, 128, 256, &gf16_suffix, true, true);

    // Scattered unaligned erasures (must stay correct regardless of route).
    let scattered: Vec<usize> = (0..64).map(|i| i * 3 + (i & 1)).collect();
    let code = GrsCode::<Gf256>::indexed(192, 128, false);
    let info: Vec<usize> = (0..128).collect();
    let sys = code.systematic(&info).unwrap();
    let enc = ShardEncoder::new_binary(&sys).unwrap();
    let sources: Vec<Vec<u8>> = (0..128).map(|r| det_bytes(r as u64 + 7, 256)).collect();
    let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut expected = vec![vec![0u8; 256]; 192];
    enc.encode_into(
        &src_refs,
        &mut expected
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    let mut damaged = expected.clone();
    for &e in &scattered {
        damaged[e].fill(0x77);
    }
    let recv_refs: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    let plan = code.recovery_plan(&scattered, true).unwrap();
    let mut ws = BatchWorkspace::new_binary(&code).unwrap();
    let mut out = vec![vec![0u8; 256]; 192];
    let rep = plan
        .recover_shards_into(
            &recv_refs,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!(rep.failed_columns, 0);
    assert_eq!(out, expected);

    // Surplus rejection still fires when n - filled > k and a surplus column is corrupted.
    let partial_erased: Vec<usize> = (0..32).collect();
    let mut bad = expected.clone();
    for &e in &partial_erased {
        bad[e].fill(0x99);
    }
    bad[191][5] ^= 0x01;
    let bad_refs: Vec<&[u8]> = bad.iter().map(Vec::as_slice).collect();
    let checked = code.recovery_plan(&partial_erased, true).unwrap();
    let mut out_bad = vec![vec![0xBBu8; 256]; 192];
    let rep_bad = checked
        .recover_shards_into(
            &bad_refs,
            &mut out_bad
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!(rep_bad.failed_columns, 1);
    assert_eq!(out_bad[0][5], 0xBB);
    assert_eq!(out_bad[0][4], expected[0][4]);
}

#[test]
fn non_contiguous_wide_dense_shard_encoding_matches_scalar() {
    // p > 64 non-contiguous parity rows with k <= 256 (exercises stacked tile path).
    {
        let (n, k, shard) = (160usize, 64usize, 64usize);
        let code = GrsCode::<Gf256>::indexed(n, k, false);
        let info: Vec<usize> = (0..k).map(|i| i * 2).collect();
        let sys = code.systematic(&info).unwrap();
        let enc = ShardEncoder::new(&sys).unwrap();
        let sources: Vec<Vec<u8>> = (0..k).map(|r| det_bytes(r as u64 + 19, shard)).collect();
        let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
        let mut out = vec![vec![0u8; shard]; n];
        enc.encode_into(
            &src_refs,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        );
        let mut ws = code.workspace().unwrap();
        let mut col_out = vec![Elem::<Gf256>::ZERO; n];
        for col in [0usize, 17, shard - 1] {
            let msg: Vec<Elem<Gf256>> = (0..k)
                .map(|r| Gf256::decode(&sources[r][col..col + 1]))
                .collect();
            sys.encode_into(&msg, &mut col_out, &mut ws).unwrap();
            for row in 0..n {
                assert_eq!(Gf256::decode(&out[row][col..col + 1]), col_out[row]);
            }
        }
    }

    // p > 64 non-contiguous parity rows with k > 256 (exercises heap-chunked source fallback in tiled path).
    {
        let (n, k, shard) = (340usize, 260usize, 16usize);
        let code = GrsCode::<Gf16>::indexed(n, k, false);
        let info: Vec<usize> = (0..k)
            .map(|i| if i < 80 { i * 2 } else { i + 80 })
            .collect();
        let sys = code.systematic(&info).unwrap();
        let enc = ShardEncoder::new(&sys).unwrap();
        let sources: Vec<Vec<u8>> = (0..k).map(|r| det_bytes(r as u64 + 31, shard)).collect();
        let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
        let mut out = vec![vec![0u8; shard]; n];
        enc.encode_into(
            &src_refs,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        );
        let mut ws = code.workspace().unwrap();
        let mut col_out = vec![Elem::<Gf16>::ZERO; n];
        let msg: Vec<Elem<Gf16>> = (0..k).map(|r| Gf16::decode(&sources[r][0..2])).collect();
        sys.encode_into(&msg, &mut col_out, &mut ws).unwrap();
        for row in 0..n {
            assert_eq!(Gf16::decode(&out[row][0..2]), col_out[row]);
        }
    }
}

fn check_syndrome_errors<F: FieldBuffer>(n: usize, k: usize, counts: &[usize]) {
    let code = GrsCode::<F>::indexed(n, k, false);
    let enc = code.coefficient_encoder();
    let mut ws = code.workspace().unwrap();
    let msg: Vec<Elem<F>> = (0..k)
        .map(|i| Elem::<F>::from_index(((i * 7 + 3) as u128) % F::ORDER).unwrap())
        .collect();
    let mut clean = vec![Elem::<F>::ZERO; n];
    enc.encode_into(&msg, &mut clean, &mut ws).unwrap();
    let radius = (n - k) / 2;

    for &errs in counts {
        let mut received = clean.clone();
        for e in 0..errs {
            let pos = (e * 13) % n;
            let mag = Elem::<F>::from_index(((e % 11) as u128) + 1).unwrap();
            received[pos] += mag;
        }
        let sentinel = vec![Elem::<F>::from_index(1).unwrap(); n];
        let mut out = sentinel.clone();
        let res = code.decode_into(&received, &[], &mut out, &mut ws);
        if errs <= radius {
            let rep = res.unwrap();
            assert_eq!(rep.errors, errs);
            assert_eq!(out, clean);
        } else {
            assert_eq!(res, Err(Error::Undecodable));
            assert_eq!(out, sentinel);
        }
    }
}

#[test]
fn padded_syndrome_and_lane_forney_char2_and_odd_char() {
    // Characteristic 2: RS(255, 223), spans scalar Forney (< 16) and lane Forney (16), plus 17.
    check_syndrome_errors::<Gf256>(255, 223, &[0, 1, 4, 8, 12, 15, 16, 17]);
    // Odd characteristic 1-byte prime: GF(251), RS(100, 68), radius = 16.
    check_syndrome_errors::<Gf251>(100, 68, &[0, 1, 8, 15, 16, 17]);
    // Odd characteristic 2-byte prime: GF(65521), RS(100, 68), radius = 16.
    check_syndrome_errors::<Gf65521>(100, 68, &[0, 8, 15, 16, 17]);
}

fn check_prepared_parity_map<F: FieldBuffer>(
    n: usize,
    k: usize,
    info: &[usize],
    scales: &[Elem<F>],
) {
    let points: Vec<grs_codec::code::ProjectivePoint<F>> = (0..n)
        .map(|i| {
            grs_codec::code::ProjectivePoint::Finite(
                Elem::<F>::from_index((i + 1) as u128).unwrap(),
            )
        })
        .collect();
    let mut is_info = vec![false; n];
    for &c in info {
        is_info[c] = true;
    }
    let non_info: Vec<usize> = (0..n).filter(|&i| !is_info[i]).collect();
    let code = GrsCode::<F>::new(points.clone(), scales.to_vec(), k).unwrap();
    let mut other_scales = scales.to_vec();
    let varied_parity = non_info[0];
    other_scales[varied_parity] *= Elem::<F>::from_index(3).unwrap();
    let other_code = GrsCode::<F>::new(points, other_scales, k).unwrap();

    let sys = code.systematic(info).unwrap();
    let other_sys = other_code.systematic(info).unwrap();
    let mut ws = code.workspace().unwrap();
    let msg: Vec<Elem<F>> = (0..k)
        .map(|i| Elem::<F>::from_index(((i * 11 + 5) as u128) % F::ORDER).unwrap())
        .collect();
    let mut cw = vec![Elem::<F>::ZERO; n];
    sys.encode_into(&msg, &mut cw, &mut ws).unwrap();

    // Check against polynomial interpolation via coefficient extraction and re-evaluation.
    let mut coeffs = vec![Elem::<F>::ZERO; k];
    code.extract_coefficients_into(&cw, &mut coeffs, &mut ws)
        .unwrap();
    let mut ref_cw = vec![Elem::<F>::ZERO; n];
    code.coefficient_encoder()
        .encode_into(&coeffs, &mut ref_cw, &mut ws)
        .unwrap();
    assert_eq!(cw, ref_cw);
    for (pos, &coord) in info.iter().enumerate() {
        assert_eq!(cw[coord], msg[pos]);
    }

    // Rebind the same workspace to a code whose non-constant multiplier change
    // alters the systematic parity map, verify against polynomial re-evaluation,
    // and switch back to the original code.
    let mut other_cw = vec![Elem::<F>::ZERO; n];
    other_sys.encode_into(&msg, &mut other_cw, &mut ws).unwrap();
    assert_ne!(other_cw[varied_parity], cw[varied_parity]);
    let mut other_coeffs = vec![Elem::<F>::ZERO; k];
    other_code
        .extract_coefficients_into(&other_cw, &mut other_coeffs, &mut ws)
        .unwrap();
    let mut other_ref = vec![Elem::<F>::ZERO; n];
    other_code
        .coefficient_encoder()
        .encode_into(&other_coeffs, &mut other_ref, &mut ws)
        .unwrap();
    assert_eq!(other_cw, other_ref);
    let mut cw_again = vec![Elem::<F>::ZERO; n];
    sys.encode_into(&msg, &mut cw_again, &mut ws).unwrap();
    assert_eq!(cw_again, cw);

    // Checked and unchecked recovery using non-prefix erasures + surplus rejection.
    let erased: Vec<usize> = non_info.iter().copied().step_by(2).collect();
    let mut damaged = cw.clone();
    for &e in &erased {
        damaged[e] = Elem::<F>::ZERO;
    }
    let plan = code.recovery_plan(&erased, true).unwrap();
    let surplus = (0..n).find(|i| !erased.contains(i) && !plan.information_set().contains(i));
    let mut recovered = vec![Elem::<F>::ZERO; n];
    plan.recover_into(&damaged, &mut recovered, &mut ws)
        .unwrap();
    assert_eq!(recovered, cw);
    if let Some(s_idx) = surplus {
        let mut bad = damaged.clone();
        bad[s_idx] += Elem::<F>::ONE;
        let sentinel = vec![Elem::<F>::from_index(1).unwrap(); n];
        let mut out_bad = sentinel.clone();
        assert_eq!(
            plan.recover_into(&bad, &mut out_bad, &mut ws),
            Err(Error::NotCodeword)
        );
        assert_eq!(out_bad, sentinel);
        // Unchecked scalar recovery regenerates every non-information coordinate
        // from the plan's information set even when a surplus observation is corrupted.
        let unchecked = code.recovery_plan(&erased, false).unwrap();
        let mut regen = vec![Elem::<F>::ZERO; n];
        unchecked.recover_into(&bad, &mut regen, &mut ws).unwrap();
        assert_eq!(regen, cw);
    }
}

#[test]
fn prepared_scalar_parity_map_reordered_scaled_and_odd_char() {
    let info_256: Vec<usize> = (0..223).map(|i| (i + 17) % 255).rev().collect();
    let scales_256: Vec<Elem<Gf256>> = (0..255)
        .map(|i| Elem::<Gf256>::from_index(((i * 5) % 255 + 1) as u128).unwrap())
        .collect();
    check_prepared_parity_map::<Gf256>(255, 223, &info_256, &scales_256);

    let info_251: Vec<usize> = (0..68).map(|i| (i + 12) % 100).rev().collect();
    let scales_251: Vec<Elem<Gf251>> = (0..100)
        .map(|i| Elem::<Gf251>::from_index(((i * 3) % 250 + 1) as u128).unwrap())
        .collect();
    check_prepared_parity_map::<Gf251>(100, 68, &info_251, &scales_251);

    let info_65521: Vec<usize> = (0..32).map(|i| (i * 2 + 5) % 64).collect();
    let scales_65521: Vec<Elem<Gf65521>> = (0..64)
        .map(|i| Elem::<Gf65521>::from_index(((i * 17) % 65520 + 1) as u128).unwrap())
        .collect();
    check_prepared_parity_map::<Gf65521>(64, 32, &info_65521, &scales_65521);
}

fn verify_cauchy_and_batch_paths<F: FieldBuffer>(
    n: usize,
    k: usize,
    extended: bool,
    erased: &[usize],
    info_order: &[usize],
    non_unit_scales: bool,
) {
    let finite = n - usize::from(extended);
    let mut points = Vec::with_capacity(n);
    for i in 0..finite {
        points.push(ProjectivePoint::Finite(
            Elem::<F>::from_index((i * 2 + 1) as u128 % F::ORDER).unwrap(),
        ));
    }
    if extended {
        points.push(ProjectivePoint::Infinity);
    }
    let scales: Vec<Elem<F>> = (0..n)
        .map(|i| {
            if non_unit_scales {
                let raw = ((i * 5 + 3) as u128) % (F::ORDER - 1) + 1;
                Elem::<F>::from_index(raw).unwrap()
            } else {
                Elem::<F>::ONE
            }
        })
        .collect();
    let code = GrsCode::<F>::new(points, scales, k).unwrap();
    let sys = code.systematic(info_order).unwrap();
    let mut scalar_ws = code.workspace().unwrap();
    let cols = 4usize;
    let shard_bytes = cols * F::BYTES;
    let mut sources = vec![vec![0u8; shard_bytes]; k];
    let mut expected_rows = vec![vec![0u8; shard_bytes]; n];
    for col in 0..cols {
        let msg: Vec<Elem<F>> = (0..k)
            .map(|r| {
                let idx = ((r * 19 + col * 37 + 5) as u128) % F::ORDER;
                let elem = Elem::<F>::from_index(idx).unwrap();
                F::encode(&mut sources[r][col * F::BYTES..(col + 1) * F::BYTES], elem);
                elem
            })
            .collect();
        let mut cw = vec![Elem::<F>::ZERO; n];
        sys.encode_into(&msg, &mut cw, &mut scalar_ws).unwrap();
        for (row, &val) in cw.iter().enumerate() {
            F::encode(
                &mut expected_rows[row][col * F::BYTES..(col + 1) * F::BYTES],
                val,
            );
        }
    }

    // ShardEncoder::new matches scalar systematic encoder across all columns.
    let src_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let shard_enc = ShardEncoder::new(&sys).unwrap();
    let mut encoded = vec![vec![0u8; shard_bytes]; n];
    shard_enc.encode_into(
        &src_refs,
        &mut encoded
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    assert_eq!(encoded, expected_rows);

    // Clean-column screen (bind_clean_screen) accepts clean shards and fixes corrupted ones.
    let mut batch_ws = BatchWorkspace::new(&code).unwrap();
    let enc_refs: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let mut clean_out = vec![vec![0u8; shard_bytes]; n];
    let mut statuses = vec![ColumnStatus::NotProcessed; cols];
    code.decode_shards_into(
        &enc_refs,
        &[],
        &mut clean_out
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
        &mut statuses,
        &mut batch_ws,
    )
    .unwrap();
    assert_eq!(clean_out, encoded);
    assert!(
        statuses
            .iter()
            .all(|s| matches!(s, ColumnStatus::Decoded(r) if r.errors == 0 && r.erasures == 0))
    );

    // bind_recovery: unchecked first, then checked on the same workspace (exercises has_surplus
    // invalidation when parity_map is absent), then surplus rejection on column 1.
    let mut damaged = encoded.clone();
    for &e in erased {
        damaged[e].fill(0xAA);
    }
    let recv_refs: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    let plan_unchecked = code.recovery_plan(erased, false).unwrap();
    let plan_checked = code.recovery_plan(erased, true).unwrap();

    let mut rec_unchecked = vec![vec![0x55u8; shard_bytes]; n];
    plan_unchecked
        .recover_shards_into(
            &recv_refs,
            &mut rec_unchecked
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
            &mut batch_ws,
        )
        .unwrap();
    assert_eq!(rec_unchecked, encoded);

    let mut rec_checked = vec![vec![0x33u8; shard_bytes]; n];
    let rep = plan_checked
        .recover_shards_into(
            &recv_refs,
            &mut rec_checked
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
            &mut batch_ws,
        )
        .unwrap();
    assert_eq!(rep.failed_columns, 0);
    assert_eq!(rec_checked, encoded);

    let surplus =
        (0..n).find(|i| !erased.contains(i) && !plan_checked.information_set().contains(i));
    if let Some(s_idx) = surplus {
        let mut bad = damaged.clone();
        let corrupt = Elem::<F>::from_index(
            (F::decode(&bad[s_idx][F::BYTES..2 * F::BYTES]).to_index() + 1) % F::ORDER,
        )
        .unwrap();
        F::encode(&mut bad[s_idx][F::BYTES..2 * F::BYTES], corrupt);
        let bad_refs: Vec<&[u8]> = bad.iter().map(Vec::as_slice).collect();
        let mut out_bad = vec![vec![0x77u8; shard_bytes]; n];
        let rep_bad = plan_checked
            .recover_shards_into(
                &bad_refs,
                &mut out_bad
                    .iter_mut()
                    .map(Vec::as_mut_slice)
                    .collect::<Vec<_>>(),
                &mut batch_ws,
            )
            .unwrap();
        assert_eq!(rep_bad.failed_columns, 1);
        assert_eq!(batch_ws.recovery_failed_columns().collect::<Vec<_>>(), [1]);
        for row in 0..n {
            assert_eq!(
                &out_bad[row][F::BYTES..2 * F::BYTES],
                vec![0x77u8; F::BYTES].as_slice()
            );
            assert_eq!(&out_bad[row][..F::BYTES], &encoded[row][..F::BYTES]);
        }

        let mut sorted_erased = erased.to_vec();
        sorted_erased.sort_unstable();
        let mut slab = vec![0x66u8; erased.len() * shard_bytes];
        let rep_slab = plan_checked
            .recover_missing_contiguous_into(&bad_refs, &mut slab, &mut batch_ws)
            .unwrap();
        assert_eq!(rep_slab.failed_columns, 1);
        for (idx, &e) in sorted_erased.iter().enumerate() {
            let row_slice = &slab[idx * shard_bytes..(idx + 1) * shard_bytes];
            assert_eq!(
                &row_slice[F::BYTES..2 * F::BYTES],
                vec![0x66u8; F::BYTES].as_slice()
            );
            assert_eq!(&row_slice[..F::BYTES], &encoded[e][..F::BYTES]);
        }
    }
}

fn verify_from_cauchy<F: FieldBuffer>(k: usize, rows: usize) {
    let col_points: Vec<Elem<F>> = (0..k)
        .map(|i| Elem::<F>::from_index((i + 1) as u128).unwrap())
        .collect();
    let row_points: Vec<Elem<F>> = (0..rows)
        .map(|j| Elem::<F>::from_index((k + j + 1) as u128).unwrap())
        .collect();
    let col_scales: Vec<Elem<F>> = (0..k)
        .map(|i| Elem::<F>::from_index(((i * 3 + 2) as u128) % (F::ORDER - 1) + 1).unwrap())
        .collect();
    let row_scales: Vec<Elem<F>> = (0..rows)
        .map(|j| Elem::<F>::from_index(((j * 7 + 3) as u128) % (F::ORDER - 1) + 1).unwrap())
        .collect();
    let parity = structmat::Cauchy::<F>::from_points(&row_points, &col_points)
        .unwrap()
        .with_scales(&row_scales, &col_scales)
        .unwrap();
    let code = GrsCode::from_cauchy(&parity).unwrap();

    // Verify exact multiplier equality against the documented representative formula.
    for (i, &y) in col_points.iter().enumerate() {
        let deriv: Elem<F> = col_points
            .iter()
            .enumerate()
            .filter_map(|(l, &z)| (l != i).then_some(y - z))
            .product();
        assert_eq!(code.multipliers()[i], (col_scales[i] * deriv).inv());
    }
    for (j, &x) in row_points.iter().enumerate() {
        let val: Elem<F> = col_points.iter().map(|&y| x - y).product();
        assert_eq!(code.multipliers()[k + j], row_scales[j] / val);
    }

    let info: Vec<usize> = (0..k).collect();
    let sys = code.systematic(&info).unwrap();
    let mut ws = code.workspace().unwrap();
    let msg: Vec<Elem<F>> = (0..k)
        .map(|i| Elem::<F>::from_index(((i * 11 + 4) as u128) % F::ORDER).unwrap())
        .collect();
    let mut cw = vec![Elem::<F>::ZERO; k + rows];
    sys.encode_into(&msg, &mut cw, &mut ws).unwrap();
    assert_eq!(&cw[..k], msg.as_slice());
    for j in 0..rows {
        let expected: Elem<F> = (0..k).map(|i| parity.coefficient(j, i) * msg[i]).sum();
        assert_eq!(cw[k + j], expected);
    }
}

#[test]
fn cauchy_direct_paths_match_across_char2_and_odd_char_fields() {
    // Small affine systematic (parity_map present) with unordered info set and non-unit scales.
    let info_20: Vec<usize> = (0..20).rev().collect();
    let erased_8 = [1, 5, 9, 13, 17, 21, 25, 29];
    verify_cauchy_and_batch_paths::<Gf256>(32, 20, false, &erased_8, &info_20, true);
    verify_cauchy_and_batch_paths::<Gf16>(32, 20, false, &erased_8, &info_20, true);
    verify_cauchy_and_batch_paths::<Mersenne31>(32, 20, false, &erased_8, &info_20, true);
    verify_cauchy_and_batch_paths::<Goldilocks>(32, 20, false, &erased_8, &info_20, true);

    // Projective (infinity present in both info_set and erased/fallback paths).
    let info_proj: Vec<usize> = (0..20).map(|i| if i == 0 { 31 } else { i }).collect();
    verify_cauchy_and_batch_paths::<Gf256>(32, 20, true, &[0, 5, 19, 31], &info_proj, true);
    verify_cauchy_and_batch_paths::<Gf16>(32, 20, true, &[0, 5, 19, 31], &info_proj, true);
    verify_cauchy_and_batch_paths::<Mersenne31>(32, 20, true, &[0, 5, 19, 31], &info_proj, true);
    verify_cauchy_and_batch_paths::<Goldilocks>(32, 20, true, &[0, 5, 19, 31], &info_proj, true);

    // Large affine Goldilocks exceeding MAX_PREPARED_PARITY_BYTES (65_536) so parity_map is None:
    // logical_row = 200 * 8 = 1600, p = 60, total = 96_000 > 65_536.
    // Exercises both Path C (unchecked, missing-only) and Path B (checked + full redundancy).
    let info_large: Vec<usize> = (0..200).collect();
    let partial_erased: Vec<usize> = (0..12).map(|i| i * 17 + 3).collect();
    verify_cauchy_and_batch_paths::<Goldilocks>(
        260,
        200,
        false,
        &partial_erased,
        &info_large,
        true,
    );
    let full_erased: Vec<usize> = (200..260).collect();
    verify_cauchy_and_batch_paths::<Goldilocks>(260, 200, false, &full_erased, &info_large, false);

    // from_cauchy batch-invert exact parity across all four fields plus k=1, rows=0 boundary.
    verify_from_cauchy::<Gf256>(12, 8);
    verify_from_cauchy::<Gf16>(16, 12);
    verify_from_cauchy::<Mersenne31>(16, 12);
    verify_from_cauchy::<Goldilocks>(16, 12);
    verify_from_cauchy::<Goldilocks>(1, 0);
}
