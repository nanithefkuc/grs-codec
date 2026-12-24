use fgf::{Elem, FieldElem, FiniteField};
use grs_codec::{code::GrsCode, error::Error};
use linear_code::{code::Encoder, decode::ErasureDecoder};
use wchannel::pattern::{first_combination, next_combination};
use wchannel::rng::Seed;
use wchannel::symbol::{ErasedFill, SymbolChannel};
type F = FiniteField<7, 1>;
fn e(x: u128) -> Elem<F> {
    Elem::<F>::from_index(x).unwrap()
}

#[test]
fn every_recoverable_erasure_set_including_infinity() {
    let code = GrsCode::<F>::indexed(8, 3, true);
    let mut expected = vec![e(0); 8];
    let enc = code.coefficient_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    enc.encode_into(&[e(3), e(6), e(2)], &mut expected, &mut ws)
        .unwrap();
    let expected_syms: Vec<u8> = expected.iter().map(|s| s.to_index() as u8).collect();
    let mut ch = SymbolChannel::qec(Seed::new(0x6250_0001).stream(0), 7, 0.0).unwrap();

    for weight in 0..=5usize {
        let mut erased = vec![0usize; weight];
        first_combination(&mut erased, 8);
        loop {
            // Pass reversed order to also stress unordered-erasure contract.
            let erased_rev: Vec<usize> = erased.iter().rev().copied().collect();
            let plan = code.recovery_plan(&erased_rev, true).unwrap();
            let mut rx_syms = expected_syms.clone();
            ch.fill_erased_at_in_place(&mut rx_syms, &erased_rev, ErasedFill::Distinct)
                .unwrap();
            let received: Vec<Elem<F>> = rx_syms.iter().map(|&s| e(u128::from(s))).collect();

            let mut out = vec![e(5); 8];
            let report = plan.recover_into(&received, &mut out, &mut ws).unwrap();
            assert_eq!(out, expected);
            assert_eq!(report.filled, weight);
            let mut again = vec![e(0); 8];
            code.recover_into(&received, &erased_rev, &mut again, &mut ws)
                .unwrap();
            assert_eq!(again, expected);

            if !next_combination(&mut erased, 8) {
                break;
            }
        }
    }
}

#[test]
fn insufficient_and_inconsistent_inputs_preserve_output() {
    let code = GrsCode::<F>::indexed(6, 3, false);
    let enc = code.coefficient_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut word = vec![e(0); 6];
    enc.encode_into(&[e(2), e(5), e(1)], &mut word, &mut ws)
        .unwrap();
    let mut out = vec![e(6); 6];
    let before = out.clone();
    assert!(matches!(
        code.recover_into(&word, &[0, 1, 2, 3], &mut out, &mut ws),
        Err(Error::InsufficientObservations { .. })
    ));
    assert_eq!(out, before);
    let mut corrupt = word.clone();
    corrupt[5] += e(1);
    let checked = code.recovery_plan(&[0], true).unwrap();
    assert_eq!(
        checked.recover_into(&corrupt, &mut out, &mut ws),
        Err(Error::NotCodeword)
    );
    assert_eq!(out, before);
    let unchecked = code.recovery_plan(&[0], false).unwrap();
    unchecked.recover_into(&corrupt, &mut out, &mut ws).unwrap();
    assert_eq!(out, word);
}

#[test]
#[should_panic(expected = "repeated coordinate")]
fn duplicate_erasure_panics_even_when_budget_exceeded() {
    let code = GrsCode::<F>::indexed(3, 2, false);
    let _ = code.recovery_plan(&[0, 0], true);
}
