use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use grs_codec::{
    batch::{BatchWorkspace, ColumnStatus, ShardEncoder},
    code::GrsCode,
};
use linear_code::code::Encoder;
type F = FiniteField<7, 1>;
fn e(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).unwrap()
}

#[test]
fn prepared_shard_encoding_is_scalar_equivalent_and_canonical() {
    let code = GrsCode::<F>::indexed(5, 3, false);
    let encoder = code.systematic(&[4, 1, 0]).unwrap();
    let prepared = ShardEncoder::new(&encoder).unwrap();
    let sources = [vec![8u8, 9, 10], vec![11, 12, 13], vec![14, 15, 16]];
    let refs: Vec<_> = sources.iter().map(Vec::as_slice).collect();
    let mut output = vec![vec![250u8; 3]; 5];
    prepared.encode_into(
        &refs,
        &mut output.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
    );
    let mut ws = encoder.encoder_workspace().unwrap();
    for col in 0..3 {
        let message: Vec<_> = sources
            .iter()
            .map(|row| F::decode(&row[col..col + 1]))
            .collect();
        let mut expected = vec![e(0); 5];
        encoder
            .encode_into(&message, &mut expected, &mut ws)
            .unwrap();
        for i in 0..5 {
            assert_eq!(output[i][col] as u128, expected[i].to_index());
            assert!(output[i][col] < 7);
        }
    }
}

#[test]
fn failed_columns_remain_untouched_and_alias_inputs_are_not_mutated() {
    let code = GrsCode::<F>::indexed(5, 3, false);
    let input = vec![vec![7u8, 7], vec![7, 7], vec![7, 7], vec![7, 8], vec![7, 8]];
    let before = input.clone();
    let refs: Vec<_> = input.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![250u8; 2]; 5];
    let mut statuses = [ColumnStatus::NotProcessed; 2];
    let mut ws = BatchWorkspace::new(&code).unwrap();
    code.decode_shards_into(
        &refs,
        &[],
        &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut statuses,
        &mut ws,
    )
    .unwrap();
    assert!(matches!(statuses[0], ColumnStatus::Decoded(_)));
    assert!(matches!(statuses[1], ColumnStatus::Failed(_)));
    for row in out {
        assert_eq!(row, [0, 250]);
    }
    assert_eq!(input, before);
}

#[test]
fn recovery_plan_reused_by_column_and_empty_payload() {
    let code = GrsCode::<F>::indexed(5, 3, false);
    let encoder = code.coefficient_encoder();
    let shard = ShardEncoder::new(&encoder).unwrap();
    let sources = [vec![1u8, 2], vec![3, 4], vec![5, 6]];
    let refs: Vec<_> = sources.iter().map(Vec::as_slice).collect();
    let mut encoded = vec![vec![0u8; 2]; 5];
    shard.encode_into(
        &refs,
        &mut encoded
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    let mut damaged = encoded.clone();
    damaged[1].fill(250);
    damaged[4].fill(251);
    let received: Vec<_> = damaged.iter().map(Vec::as_slice).collect();
    let plan = code.recovery_plan(&[4, 1], true).unwrap();
    let mut ws = BatchWorkspace::new(&code).unwrap();
    let mut out = vec![vec![250u8; 2]; 5];
    let report = plan
        .recover_shards_into(
            &received,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!(out, encoded);
    assert_eq!(report.filled, 2);
    assert_eq!(report.failed_columns, 0);
    assert_eq!(ws.recovery_failed_columns().count(), 0);
    let sources = [&[][..]; 3];
    let mut empty = vec![Vec::new(); 5];
    shard.encode_into(
        &sources,
        &mut empty.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
    );
    let received = [&[][..]; 5];
    code.decode_shards_into(
        &received,
        &[],
        &mut empty.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut [],
        &mut ws,
    )
    .unwrap();
}

#[test]
fn wide_symbol_lanes_are_not_individual_bytes() {
    type G = fgf::prime::Goldilocks;
    let code = GrsCode::<G>::indexed(5, 3, true);
    let encoder = code.coefficient_encoder();
    let prepared = ShardEncoder::new(&encoder).unwrap();
    let sources: Vec<Vec<u8>> = (1..=3)
        .map(|i| {
            let mut row = vec![0; 16];
            G::encode(&mut row[..8], Elem::<G>::from_index(i).unwrap());
            G::encode(&mut row[8..], Elem::<G>::from_index(i + 3).unwrap());
            row
        })
        .collect();
    let refs: Vec<_> = sources.iter().map(Vec::as_slice).collect();
    let mut encoded = vec![vec![0; 16]; 5];
    prepared.encode_into(
        &refs,
        &mut encoded
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    let refs: Vec<_> = encoded.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![0; 16]; 5];
    let mut statuses = [ColumnStatus::NotProcessed; 2];
    code.decode_shards_into(
        &refs,
        &[0, 4],
        &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut statuses,
        &mut BatchWorkspace::new(&code).unwrap(),
    )
    .unwrap();
    assert_eq!(out, encoded);
}

#[test]
fn surplus_rejected_columns_are_reported_and_left_unchanged() {
    let code = GrsCode::<F>::indexed(5, 3, false);
    let encoder = code.coefficient_encoder();
    let shard = ShardEncoder::new(&encoder).unwrap();
    let sources = [vec![1u8, 2, 3], vec![3, 4, 5], vec![5, 6, 0]];
    let refs: Vec<_> = sources.iter().map(Vec::as_slice).collect();
    let mut encoded = vec![vec![0u8; 3]; 5];
    shard.encode_into(
        &refs,
        &mut encoded
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>(),
    );
    let mut damaged = encoded.clone();
    damaged[4].fill(6);
    damaged[2][1] = (damaged[2][1] + 1) % 7;
    let received: Vec<_> = damaged.iter().map(Vec::as_slice).collect();
    let plan = code.recovery_plan(&[4], true).unwrap();
    let mut ws = BatchWorkspace::new(&code).unwrap();

    let mut out = vec![vec![250u8; 3]; 5];
    let report = plan
        .recover_shards_into(
            &received,
            &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            &mut ws,
        )
        .unwrap();
    assert_eq!(report.failed_columns, 1);
    assert_eq!(ws.recovery_failed_columns().collect::<Vec<_>>(), [1]);
    for (row, expected) in out.iter().zip(&encoded) {
        assert_eq!([row[0], row[1], row[2]], [expected[0], 250, expected[2]]);
    }

    let mut slab = vec![250u8; 3];
    let report = plan
        .recover_missing_contiguous_into(&received, &mut slab, &mut ws)
        .unwrap();
    assert_eq!(report.failed_columns, 1);
    assert_eq!(ws.recovery_failed_columns().collect::<Vec<_>>(), [1]);
    assert_eq!(slab, [encoded[4][0], 250, encoded[4][2]]);

    let unchecked = code.recovery_plan(&[4], false).unwrap();
    let report = unchecked
        .recover_missing_contiguous_into(&received, &mut slab, &mut ws)
        .unwrap();
    assert_eq!(report.failed_columns, 0);
    assert_eq!(ws.recovery_failed_columns().count(), 0);
}

#[test]
#[should_panic(expected = "status count")]
fn status_geometry_checked_before_empty_payload_execution() {
    let code = GrsCode::<F>::indexed(5, 3, false);
    let mut output = vec![Vec::new(); 5];
    let _ = code.decode_shards_into(
        &[&[][..]; 5],
        &[],
        &mut output.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        &mut [ColumnStatus::NotProcessed],
        &mut BatchWorkspace::new(&code).unwrap(),
    );
}
