use fgf::{Elem, FieldElem, FiniteField};
use grs_codec::{
    code::{GrsCode, ProjectivePoint as P},
    error::Error,
};
use linear_code::code::{Code, Encoder, Membership};
type F = FiniteField<7, 1>;
fn e(x: u128) -> Elem<F> {
    Elem::<F>::from_index(x).unwrap()
}

#[test]
fn weighted_coefficients_and_every_ordered_information_set() {
    let points = vec![
        P::Infinity,
        P::Finite(e(0)),
        P::Finite(e(4)),
        P::Finite(e(2)),
        P::Finite(e(6)),
    ];
    let code = GrsCode::new(points, vec![e(2), e(3), e(4), e(5), e(6)], 3).unwrap();
    let encoder = code.coefficient_encoder();
    let mut ws = encoder.encoder_workspace().unwrap();
    let message = [e(3), e(2), e(0)];
    let mut word = vec![e(0); 5];
    encoder.encode_into(&message, &mut word, &mut ws).unwrap();
    for (i, p) in code.points().iter().enumerate() {
        let f = match p {
            P::Infinity => message[2],
            P::Finite(x) => message[0] + message[1] * *x + message[2] * *x * *x,
        };
        assert_eq!(word[i], code.multipliers()[i] * f);
    }
    for a in 0..5 {
        for b in 0..5 {
            for c in 0..5 {
                if a == b || a == c || b == c {
                    continue;
                }
                let plan = code.systematic(&[a, b, c]).unwrap();
                let msg = [word[a], word[b], word[c]];
                let mut actual = vec![e(6); 5];
                plan.encode_into(&msg, &mut actual, &mut ws).unwrap();
                assert_eq!(actual, word);
                let mut extracted = [e(6); 3];
                plan.extract_into(&word, &mut extracted);
                assert_eq!(extracted, msg);
                let mut verified = [e(6); 3];
                plan.verify_and_extract_into(&word, &mut verified, &mut ws)
                    .unwrap();
                assert_eq!(verified, msg);
            }
        }
    }
    let mut extracted = [e(6); 3];
    code.extract_coefficients_into(&word, &mut extracted, &mut ws)
        .unwrap();
    assert_eq!(extracted, message);
    let mut bad = word.clone();
    bad[1] += e(1);
    assert!(matches!(
        code.extract_coefficients_into(&bad, &mut extracted, &mut ws),
        Err(Error::NotCodeword)
    ));
    assert_eq!(extracted, message);
}

#[test]
fn cauchy_constructor_matches_signed_output_input_matrix() {
    let parity = structmat::Cauchy::<F>::from_points(&[e(3), e(4), e(5)], &[e(0), e(1)])
        .unwrap()
        .with_scales(&[e(2), e(3), e(4)], &[e(5), e(6)])
        .unwrap();
    let code = GrsCode::from_cauchy(&parity).unwrap();
    let plan = code.systematic(&[0, 1]).unwrap();
    let msg = [e(2), e(6)];
    let mut word = vec![e(0); 5];
    plan.encode_into(&msg, &mut word, &mut plan.encoder_workspace().unwrap())
        .unwrap();
    assert_eq!(&word[..2], &msg);
    for j in 0..3 {
        assert_eq!(
            word[j + 2],
            parity.coefficient(j, 0) * msg[0] + parity.coefficient(j, 1) * msg[1]
        );
    }
}

#[test]
fn cyclic_and_shortened_check_conventions() {
    for b in 0..6 {
        for (n, full) in [(6, true), (5, false)] {
            let code = if full {
                GrsCode::<F>::cyclic(n, 3, e(3), b).unwrap()
            } else {
                GrsCode::<F>::consecutive_checks(n, 3, e(3), b).unwrap()
            };
            let enc = code.coefficient_encoder();
            let mut word = vec![e(0); n];
            enc.encode_into(
                &[e(2), e(4), e(1)],
                &mut word,
                &mut enc.encoder_workspace().unwrap(),
            )
            .unwrap();
            for j in 0..n - 3 {
                let sum: Elem<F> = word
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v * e(3).pow(i as u128 * (b + j as u128)))
                    .sum();
                assert_eq!(sum, e(0));
            }
        }
    }
    assert!(matches!(
        GrsCode::<F>::cyclic(6, 3, e(2), 0),
        Err(Error::RootOrder)
    ));
}

#[test]
fn checked_data_and_single_infinity_endpoint() {
    assert!(matches!(
        GrsCode::<F>::new(vec![P::Infinity, P::Infinity], vec![e(1); 2], 1),
        Err(Error::DuplicatePoint { .. })
    ));
    assert!(matches!(
        GrsCode::<F>::new(vec![P::Finite(e(0))], vec![e(0)], 1),
        Err(Error::ZeroMultiplier { .. })
    ));
    let code = GrsCode::<F>::new(vec![P::Infinity], vec![e(3)], 1).unwrap();
    let plan = code.systematic(&[0]).unwrap();
    let mut word = [e(0)];
    plan.encode_into(&[e(5)], &mut word, &mut plan.encoder_workspace().unwrap())
        .unwrap();
    assert_eq!(word, [e(5)]);
    let mut coeff = [e(0)];
    code.extract_coefficients_into(&word, &mut coeff, &mut plan.encoder_workspace().unwrap())
        .unwrap();
    assert_eq!(coeff, [e(4)]);
}

#[test]
fn workspace_reuse_does_not_cache_another_support() {
    let first = GrsCode::<F>::indexed(5, 3, false);
    let second = GrsCode::<F>::new(
        vec![
            P::Finite(e(6)),
            P::Infinity,
            P::Finite(e(0)),
            P::Finite(e(3)),
            P::Finite(e(2)),
        ],
        vec![e(2); 5],
        3,
    )
    .unwrap();
    let mut ws = Membership::membership_workspace(&first).unwrap();
    for code in [&first, &second, &first] {
        let mut word = vec![e(0); code.length()];
        code.coefficient_encoder()
            .encode_into(&[e(2), e(1), e(6)], &mut word, &mut ws)
            .unwrap();
        assert!(code.contains(&word, &mut ws).unwrap());
    }
}

#[test]
#[should_panic(expected = "repeated coordinate")]
fn repeated_information_coordinate_is_geometry_misuse() {
    let code = GrsCode::<F>::indexed(5, 3, false);
    let _ = code.systematic(&[0, 0, 2]);
}
