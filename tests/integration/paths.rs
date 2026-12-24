//! Behavior of trait-level entry points, infinity erasures, beyond-radius
//! syndrome decoding, clean-column shard screening, parity-only shard
//! encoding, and empty shard payloads.

use fgf::{
    Elem, FieldBuffer, FieldElem, FiniteField,
    binary::{Polynomial, RS},
};
use grs_codec::{
    batch::{BatchWorkspace, ColumnStatus, ShardEncoder},
    code::GrsCode,
    decode::DecodeReport,
    error::Error,
    recover::RecoveryReport,
};
use linear_code::{
    code::{Code, Encoder, Membership},
    decode::{ErasureDecoder, UniqueDecoder},
};
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, FrameAddress, Seed};
use wchannel::symbol::SymbolChannel;

type F7 = FiniteField<7, 1>;
type Gf256 = FiniteField<2, 8, Polynomial<RS>>;

fn e7(i: u128) -> Elem<F7> {
    Elem::<F7>::from_index(i).unwrap()
}

fn encode_coefficients<F: FieldBuffer>(code: &GrsCode<F>, message: &[Elem<F>]) -> Vec<Elem<F>> {
    let mut word = vec![Elem::<F>::ZERO; code.length()];
    let mut ws = code.workspace().unwrap();
    code.coefficient_encoder()
        .encode_into(message, &mut word, &mut ws)
        .unwrap();
    word
}

#[test]
fn erasure_decoder_trait_agrees_with_recovery_plan() {
    let code = GrsCode::<F7>::indexed(8, 3, true);
    let infinity = code.infinity().unwrap();
    let sent = encode_coefficients(&code, &[e7(2), e7(5), e7(3)]);
    let erased = [0, infinity];
    let mut received = sent.clone();
    received[0] += e7(4);
    received[infinity] += e7(1);

    let mut ws = code.erasure_workspace().unwrap();
    let mut out = vec![e7(0); 8];
    let report =
        ErasureDecoder::recover_into(&code, &received, &erased, &mut out, &mut ws).unwrap();
    assert_eq!(report, RecoveryReport { filled: 2 });
    assert_eq!(out, sent);

    let plan = code.recovery_plan(&erased, true).unwrap();
    let mut plan_ws = plan.workspace().unwrap();
    let mut plan_out = vec![e7(6); 8];
    assert_eq!(
        plan.recover_into(&received, &mut plan_out, &mut plan_ws)
            .unwrap(),
        RecoveryReport { filled: 2 }
    );
    assert_eq!(plan_out, sent);
}

#[test]
fn coefficient_extraction_round_trips_and_keeps_output_on_non_codeword() {
    let code = GrsCode::<F7>::indexed(6, 3, false);
    let message = [e7(1), e7(0), e7(6)];
    let word = encode_coefficients(&code, &message);
    let encoder = code.coefficient_encoder();
    let mut ws = code.workspace().unwrap();
    let mut out = vec![e7(0); 3];
    encoder.extract_into(&word, &mut out, &mut ws).unwrap();
    assert_eq!(out, message);

    let mut corrupted = word;
    corrupted[4] += e7(1);
    let mut kept = vec![e7(3); 3];
    assert_eq!(
        encoder.extract_into(&corrupted, &mut kept, &mut ws),
        Err(Error::NotCodeword)
    );
    assert_eq!(kept, vec![e7(3); 3]);
}

#[test]
fn erased_infinity_with_an_error_decodes_within_the_bound() {
    // n - k = 5 admits one error plus two erasures, one of them at infinity.
    let code = GrsCode::<F7>::indexed(8, 3, true);
    let infinity = code.infinity().unwrap();
    let sent = encode_coefficients(&code, &[e7(4), e7(1), e7(2)]);
    let mut received = sent.clone();
    received[1] += e7(3);
    received[2] += e7(5);
    received[infinity] += e7(2);
    let mut ws = code.decode_workspace().unwrap();
    let mut out = vec![e7(0); 8];
    let report = code
        .decode_into(&received, &[infinity, 2], &mut out, &mut ws)
        .unwrap();
    assert_eq!(
        report,
        DecodeReport {
            errors: 1,
            erasures: 2
        }
    );
    assert_eq!(out, sent);
}

#[test]
fn errors_only_decoding_beyond_the_radius_never_returns_a_far_word() {
    let code = GrsCode::<Gf256>::indexed(255, 223, false);
    let seed = Seed::new(0x5eed);
    let mut msg_bytes = [0u8; 223];
    seed.stream(0)
        .rng(Domain::Source)
        .fill_bytes(&mut msg_bytes);
    let message: Vec<_> = msg_bytes
        .iter()
        .map(|&b| Elem::<Gf256>::from_index(u128::from(b)).unwrap())
        .collect();
    let sent = encode_coefficients(&code, &message);
    let sent_raw: Vec<u8> = sent.iter().map(|s| s.to_index() as u8).collect();
    let mut ws = code.decode_workspace().unwrap();
    let mut membership = code.workspace().unwrap();
    let mut undecodable = 0;
    let mut scratch = vec![0usize; 255];
    for (frame, weight) in (17..=120).chain(17..=40).enumerate() {
        let key = seed.frame(FrameAddress {
            link: 1,
            frame: frame as u64,
        });
        let mut positions = vec![0usize; weight];
        PatternSampler::new(key).support_into(255, &mut positions, &mut scratch);
        let mut rx_raw = sent_raw.clone();
        SymbolChannel::qsc(key, 256, 0.0)
            .unwrap()
            .substitute_at_in_place(&mut rx_raw, &positions)
            .unwrap();
        let received: Vec<Elem<Gf256>> = rx_raw
            .iter()
            .map(|&b| Elem::<Gf256>::from_index(u128::from(b)).unwrap())
            .collect();
        let mut out = vec![Elem::<Gf256>::ZERO; 255];
        match code.decode_into(&received, &[], &mut out, &mut ws) {
            Ok(report) => {
                let distance = out.iter().zip(&received).filter(|(a, b)| a != b).count();
                assert_eq!(report.errors, distance);
                assert!(distance <= 16, "weight {weight}: distance {distance}");
                assert!(code.contains(&out, &mut membership).unwrap());
            }
            Err(error) => {
                assert_eq!(error, Error::Undecodable, "weight {weight}");
                assert!(out.iter().all(|s| *s == Elem::<Gf256>::ZERO));
                undecodable += 1;
            }
        }
    }
    assert!(undecodable > 0);
}

fn shard_rows(code: &GrsCode<F7>, columns: &[[u128; 2]]) -> Vec<Vec<u8>> {
    let encoder = code.systematic(&[0, 1]).unwrap();
    let prepared = ShardEncoder::new(&encoder).unwrap();
    let sources: Vec<Vec<u8>> = (0..2)
        .map(|row| columns.iter().map(|c| c[row] as u8).collect())
        .collect();
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut rows = vec![vec![0u8; columns.len()]; code.length()];
    prepared.encode_into(
        &refs,
        &mut rows.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
    );
    rows
}

#[test]
fn clean_and_partially_corrupted_shard_columns_decode() {
    let code = GrsCode::<F7>::indexed(6, 2, false);
    let encoded = shard_rows(&code, &[[1, 2], [3, 4], [6, 0], [5, 5]]);
    let mut ws = BatchWorkspace::new(&code).unwrap();
    let clean = DecodeReport {
        errors: 0,
        erasures: 0,
    };

    let refs: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![9u8; 4]; 6];
    let mut statuses = [ColumnStatus::NotProcessed; 4];
    code.decode_shards_into(
        &refs,
        &[],
        &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut statuses,
        &mut ws,
    )
    .unwrap();
    assert_eq!(statuses, [ColumnStatus::Decoded(clean); 4]);
    assert_eq!(out, encoded);

    let mut received = encoded.clone();
    received[0][1] = (received[0][1] + 1) % 7;
    received[5][1] = (received[5][1] + 3) % 7;
    received[3][2] = (received[3][2] + 2) % 7;
    let refs: Vec<&[u8]> = received.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![9u8; 4]; 6];
    code.decode_shards_into(
        &refs,
        &[],
        &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut statuses,
        &mut ws,
    )
    .unwrap();
    assert_eq!(
        statuses,
        [
            ColumnStatus::Decoded(clean),
            ColumnStatus::Decoded(DecodeReport {
                errors: 2,
                erasures: 0
            }),
            ColumnStatus::Decoded(DecodeReport {
                errors: 1,
                erasures: 0
            }),
            ColumnStatus::Decoded(clean),
        ]
    );
    assert_eq!(out, encoded);
}

#[test]
fn parity_only_shard_encoding_matches_full_encoding() {
    let code = GrsCode::<F7>::indexed(7, 3, false);
    let encoder = code.systematic(&[0, 1, 2]).unwrap();
    let prepared = ShardEncoder::new(&encoder).unwrap();
    assert!(!prepared.uses_additive_fft());
    let sources = [vec![1u8, 6, 0, 3], vec![2, 2, 5, 4], vec![0, 1, 6, 6]];
    let refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut full = vec![vec![0u8; 4]; 7];
    prepared.encode_into(
        &refs,
        &mut full.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
    );
    let parity_rows = prepared.parity_rows().to_vec();
    assert_eq!(parity_rows, [3, 4, 5, 6]);

    let mut parities = vec![vec![0u8; 4]; parity_rows.len()];
    prepared.encode_parity_into(
        &refs,
        &mut parities
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    let mut slab = vec![0u8; 4 * parity_rows.len()];
    prepared.encode_parity_contiguous_into(&refs, &mut slab);
    for (index, &row) in parity_rows.iter().enumerate() {
        assert_eq!(parities[index], full[row]);
        assert_eq!(&slab[index * 4..index * 4 + 4], full[row].as_slice());
    }
}

#[test]
fn empty_shard_payloads_report_the_plan_and_write_nothing() {
    let code = GrsCode::<F7>::indexed(6, 2, false);
    let plan = code.recovery_plan(&[1, 4], true).unwrap();
    let mut ws = BatchWorkspace::new(&code).unwrap();
    let received = vec![Vec::<u8>::new(); 6];
    let refs: Vec<&[u8]> = received.iter().map(Vec::as_slice).collect();
    let mut out = vec![Vec::<u8>::new(); 6];
    let report = plan
        .recover_shards_into(
            &refs,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!((report.filled, report.failed_columns), (2, 0));
    let report = plan
        .recover_missing_contiguous_into(&refs, &mut [], &mut ws)
        .unwrap();
    assert_eq!((report.filled, report.failed_columns), (2, 0));
    assert_eq!(ws.recovery_failed_columns().count(), 0);
}

#[test]
fn gao_decoding_beyond_the_radius_never_returns_a_far_word() {
    // Infinity-bearing codes, and every erasure pattern, use the Gao decoder.
    let seed = Seed::new(0xdec0de);
    for (case_idx, (extended, erased)) in [(true, &[][..]), (true, &[0][..]), (false, &[3][..])]
        .into_iter()
        .enumerate()
    {
        let length = if extended { 8 } else { 7 };
        let code = GrsCode::<F7>::indexed(length, 2, extended);
        let radius = (length - 2 - erased.len()) / 2;
        let sent = encode_coefficients(&code, &[e7(3), e7(6)]);
        let sent_raw: Vec<u8> = sent.iter().map(|s| s.to_index() as u8).collect();
        let eligible: Vec<usize> = (0..length).filter(|i| !erased.contains(i)).collect();
        let mut scratch = vec![0usize; eligible.len()];
        let mut ws = code.decode_workspace().unwrap();
        let mut membership = code.workspace().unwrap();
        let mut undecodable = 0;
        for trial in 0..200usize {
            let key = seed.frame(FrameAddress {
                link: case_idx as u64,
                frame: trial as u64,
            });
            let weight = radius + 1 + trial % (length - erased.len() - radius);
            let mut positions = vec![0usize; weight];
            PatternSampler::new(key).support_in_subset_into(
                &eligible,
                &mut positions,
                &mut scratch,
            );
            let mut rx_raw = sent_raw.clone();
            SymbolChannel::qsc(key, 7, 0.0)
                .unwrap()
                .substitute_at_in_place(&mut rx_raw, &positions)
                .unwrap();
            let received: Vec<Elem<F7>> = rx_raw.iter().map(|&s| e7(u128::from(s))).collect();
            let mut out = vec![e7(0); length];
            match code.decode_into(&received, erased, &mut out, &mut ws) {
                Ok(report) => {
                    let distance = (0..length)
                        .filter(|i| !erased.contains(i) && out[*i] != received[*i])
                        .count();
                    assert_eq!(report.errors, distance);
                    assert!(distance <= radius);
                    assert!(code.contains(&out, &mut membership).unwrap());
                }
                Err(error) => {
                    assert_eq!(error, Error::Undecodable);
                    assert_eq!(out, vec![e7(0); length]);
                    undecodable += 1;
                }
            }
        }
        assert!(undecodable > 0);
    }
}

#[test]
fn roots_without_the_required_order_are_rejected() {
    // 2 has order 3 in GF(7); 3 has order 6.
    assert_eq!(
        GrsCode::<F7>::cyclic(6, 2, e7(0), 1).unwrap_err(),
        Error::RootOrder
    );
    assert_eq!(
        GrsCode::<F7>::cyclic(6, 2, e7(2), 1).unwrap_err(),
        Error::RootOrder
    );
    assert_eq!(
        GrsCode::<F7>::consecutive_checks(5, 2, e7(0), 1).unwrap_err(),
        Error::RootOrder
    );
    assert_eq!(
        GrsCode::<F7>::consecutive_checks(5, 2, e7(2), 1).unwrap_err(),
        Error::RootOrder
    );
    assert!(GrsCode::<F7>::consecutive_checks(3, 2, e7(2), 1).is_ok());
}

#[test]
fn every_error_variant_renders_a_distinct_message() {
    let variants = [
        Error::DuplicatePoint {
            first: 0,
            second: 1,
        },
        Error::ZeroMultiplier { index: 0 },
        Error::RootOrder,
        Error::InsufficientObservations {
            available: 1,
            required: 2,
        },
        Error::NotCodeword,
        Error::Undecodable,
        Error::Allocation { context: "buffer" },
        Error::MatrixCapacity,
    ];
    let messages: Vec<String> = variants
        .iter()
        .map(|error| {
            let error: &dyn core::error::Error = error;
            error.to_string()
        })
        .collect();
    for (i, message) in messages.iter().enumerate() {
        assert!(!message.is_empty());
        assert!(messages[i + 1..].iter().all(|other| other != message));
    }
}

#[test]
fn systematic_verify_and_extract_rejects_non_codewords_without_writing() {
    let code = GrsCode::<F7>::indexed(7, 3, true);
    let encoder = code.systematic(&[5, 0, 2]).unwrap();
    let mut ws = code.workspace().unwrap();
    let mut word = vec![e7(0); 7];
    encoder
        .encode_into(&[e7(4), e7(1), e7(6)], &mut word, &mut ws)
        .unwrap();
    let mut out = vec![e7(0); 3];
    encoder
        .verify_and_extract_into(&word, &mut out, &mut ws)
        .unwrap();
    assert_eq!(out, [e7(4), e7(1), e7(6)]);

    word[6] += e7(1);
    let mut kept = vec![e7(2); 3];
    assert_eq!(
        encoder.verify_and_extract_into(&word, &mut kept, &mut ws),
        Err(Error::NotCodeword)
    );
    assert_eq!(kept, vec![e7(2); 3]);
}

/// Encoded shards, a received copy whose column 1 the scalar decoder rejects
/// for `erased`, and that column index.
fn received_with_failing_column(
    code: &GrsCode<F7>,
    erased: &[usize],
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>, usize) {
    // Search a deterministic error pattern the scalar decoder rejects.
    let encoded = shard_rows(code, &[[1, 2], [3, 4], [6, 0]]);
    let seed = Seed::new(0xfa11);
    let mut ws = code.decode_workspace().unwrap();
    let mut scratch = [0usize; 6];
    let mut er_flags = [false; 6];
    for frame in 0u64.. {
        let key = seed.frame(FrameAddress { link: 0, frame });
        let mut col_raw: Vec<u8> = encoded.iter().map(|row| row[1]).collect();
        SymbolChannel::qsc(key, 7, 0.0)
            .unwrap()
            .fixed_weight_in_place(&mut col_raw, 4, 0, &mut er_flags, &mut scratch)
            .unwrap();
        let word: Vec<Elem<F7>> = col_raw.iter().map(|&s| e7(u128::from(s))).collect();
        let mut out = vec![e7(0); 6];
        if code.decode_into(&word, erased, &mut out, &mut ws) == Err(Error::Undecodable) {
            let mut received = encoded.clone();
            for (row, &symbol) in received.iter_mut().zip(&col_raw) {
                row[1] = symbol;
            }
            return (encoded, received, 1);
        }
    }
    unreachable!()
}

#[test]
fn undecodable_shard_columns_fail_while_others_decode() {
    let code = GrsCode::<F7>::indexed(6, 2, false);
    for erased in [&[][..], &[4][..]] {
        let (encoded, received, failing) = received_with_failing_column(&code, erased);
        let refs: Vec<&[u8]> = received.iter().map(Vec::as_slice).collect();
        let mut out = vec![vec![9u8; 3]; 6];
        let mut statuses = [ColumnStatus::NotProcessed; 3];
        let mut ws = BatchWorkspace::new(&code).unwrap();
        code.decode_shards_into(
            &refs,
            erased,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            &mut statuses,
            &mut ws,
        )
        .unwrap();
        for column in 0..3 {
            if column == failing {
                assert_eq!(statuses[column], ColumnStatus::Failed(Error::Undecodable));
                assert!(out.iter().all(|row| row[column] == 9));
            } else {
                assert!(matches!(statuses[column], ColumnStatus::Decoded(_)));
                assert!(
                    out.iter()
                        .zip(&encoded)
                        .all(|(o, e)| o[column] == e[column])
                );
            }
        }
    }
}

#[test]
fn dense_missing_row_recovery_matches_the_erased_rows() {
    let code = GrsCode::<F7>::indexed(6, 2, false);
    let encoded = shard_rows(&code, &[[1, 2], [3, 4], [6, 0], [5, 5]]);
    let plan = code.recovery_plan(&[0, 3, 5], false).unwrap();
    let mut ws = BatchWorkspace::new(&code).unwrap();
    let mut received = encoded.clone();
    for row in [0, 3, 5] {
        received[row].fill(6);
    }
    let refs: Vec<&[u8]> = received.iter().map(Vec::as_slice).collect();
    let mut slab = vec![0u8; 3 * 4];
    let report = plan
        .recover_missing_contiguous_into(&refs, &mut slab, &mut ws)
        .unwrap();
    assert_eq!((report.filled, report.failed_columns), (3, 0));
    assert_eq!(slab, [&encoded[0][..], &encoded[3], &encoded[5]].concat());
}

#[test]
fn empty_payload_parity_encoding_writes_nothing() {
    let code = GrsCode::<F7>::indexed(5, 2, false);
    let encoder = code.systematic(&[0, 1]).unwrap();
    let prepared = ShardEncoder::new(&encoder).unwrap();
    assert!(core::ptr::eq(prepared.code(), &code));
    let sources = [&[][..], &[][..]];
    let mut parities = vec![Vec::<u8>::new(); 3];
    prepared.encode_parity_into(
        &sources,
        &mut parities
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    prepared.encode_parity_contiguous_into(&sources, &mut []);
    assert!(parities.iter().all(Vec::is_empty));
}

#[test]
fn debug_views_track_prepared_state() {
    let code = GrsCode::<F7>::indexed(6, 2, false);
    let encoder = code.systematic(&[0, 1]).unwrap();
    let prepared = ShardEncoder::new(&encoder).unwrap();
    assert!(format!("{prepared:?}").contains("parity_rows: 4"));

    let mut ws = BatchWorkspace::new(&code).unwrap();
    let unbound = format!("{ws:?}");
    assert!(unbound.contains("recovery_cached: false"));
    let plan = code.recovery_plan(&[2], false).unwrap();
    let received = vec![Vec::<u8>::from([1u8]); 6];
    let refs: Vec<&[u8]> = received.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![0u8; 1]; 6];
    plan.recover_shards_into(
        &refs,
        &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut ws,
    )
    .unwrap();
    assert!(format!("{ws:?}").contains("recovery_cached: true"));
}

#[test]
fn cyclic_root_of_larger_order_is_rejected() {
    // 3 has order 6 in GF(7), so its first four powers do not close an orbit.
    assert_eq!(
        GrsCode::<F7>::cyclic(4, 2, e7(3), 0).unwrap_err(),
        Error::RootOrder
    );
    let code = GrsCode::<F7>::cyclic(6, 2, e7(3), 0).unwrap();
    assert!(core::ptr::eq(ErasureDecoder::code(&code), &code));
}

#[test]
fn corrupted_infinity_symbol_is_corrected_with_a_finite_error() {
    let code = GrsCode::<F7>::indexed(8, 3, true);
    let infinity = code.infinity().unwrap();
    let sent = encode_coefficients(&code, &[e7(5), e7(2), e7(4)]);
    let mut received = sent.clone();
    received[infinity] += e7(3);
    received[1] += e7(6);
    let mut ws = code.decode_workspace().unwrap();
    let mut out = vec![e7(0); 8];
    let report = code.decode_into(&received, &[], &mut out, &mut ws).unwrap();
    assert_eq!(
        report,
        DecodeReport {
            errors: 2,
            erasures: 0
        }
    );
    assert_eq!(out, sent);
}
