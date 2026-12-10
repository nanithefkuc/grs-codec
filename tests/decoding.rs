use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};
use grs_codec::{
    code::{GrsCode, ProjectivePoint as P},
    error::Error,
};
use linear_code::{code::Encoder, decode::UniqueDecoder};

fn elem<F: Field>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).unwrap()
}
fn exercise<F: FieldBuffer>(n: usize, k: usize, extended: bool) {
    let code = GrsCode::<F>::indexed(n, k, extended);
    let encoder = code.coefficient_encoder();
    let mut ws = encoder.encoder_workspace().unwrap();
    let message: Vec<_> = (0..k)
        .map(|i| elem::<F>((i as u128 + 1) % F::ORDER))
        .collect();
    let mut expected = vec![Elem::<F>::ZERO; n];
    encoder
        .encode_into(&message, &mut expected, &mut ws)
        .unwrap();
    let mut received = expected.clone();
    received[0] += Elem::<F>::ONE;
    received[n - 1] += Elem::<F>::ONE;
    let mut out = vec![Elem::<F>::ZERO; n];
    let report = code.decode_into(&received, &[], &mut out, &mut ws).unwrap();
    assert_eq!(out, expected);
    assert_eq!(report.errors, 2);
    if n - k >= 4 {
        let mut received = expected.clone();
        received[n - 1] += Elem::<F>::ONE;
        received[0] = Elem::<F>::ZERO;
        received[1] = Elem::<F>::ZERO;
        code.decode_into(&received, &[1, 0], &mut out, &mut ws)
            .unwrap();
        assert_eq!(out, expected);
    }
}

#[test]
fn affine_and_projective_binary_lengths() {
    type F = FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::RS }>>;
    exercise::<F>(255, 251, false);
    exercise::<F>(256, 252, false);
    exercise::<F>(257, 253, true);
}
#[test]
fn wider_prime_and_extension_presentations() {
    type F16 = FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;
    exercise::<F16>(9, 4, true);
    exercise::<FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::AES }>>>(9, 4, true);
    exercise::<fgf::prime::Mersenne31>(7, 3, false);
    exercise::<fgf::prime::Goldilocks>(7, 3, true);
    exercise::<fgf::extension::QuadMersenne31>(9, 4, true);
}

#[test]
fn odd_characteristic_infinity_and_zero_errors_at_boundary() {
    type F = FiniteField<7, 1>;
    for infinity in [0, 4, 7] {
        let mut points: Vec<_> = (0..7).map(|i| P::Finite(elem::<F>(i))).collect();
        points.insert(infinity, P::Infinity);
        let scales = (0..8).map(|i| elem::<F>((i % 6 + 1) as u128)).collect();
        let code = GrsCode::new(points, scales, 3).unwrap();
        let encoder = code.coefficient_encoder();
        let mut ws = encoder.encoder_workspace().unwrap();
        let mut expected = vec![Elem::<F>::ZERO; 8];
        encoder
            .encode_into(
                &[elem::<F>(2), elem::<F>(5), elem::<F>(3)],
                &mut expected,
                &mut ws,
            )
            .unwrap();
        let zero = code
            .points()
            .iter()
            .position(|p| *p == P::Finite(Elem::<F>::ZERO))
            .unwrap();
        let erased = (0..8).find(|&i| i != infinity && i != zero).unwrap();
        let mut received = expected.clone();
        received[zero] += Elem::<F>::ONE;
        received[infinity] += elem::<F>(2);
        received[erased] = elem::<F>(6);
        let mut out = vec![elem::<F>(6); 8];
        let report = code
            .decode_into(&received, &[erased], &mut out, &mut ws)
            .unwrap();
        assert_eq!(out, expected);
        assert_eq!(report.errors, 2);
        assert_eq!(report.erasures, 1);
        let mut received = expected.clone();
        received[zero] += Elem::<F>::ONE;
        code.decode_into(&received, &[infinity], &mut out, &mut ws)
            .unwrap();
        assert_eq!(out, expected);
    }
}

#[test]
fn exhaustive_ternary_projective_decoding_ball() {
    type F = FiniteField<3, 1>;
    let code = GrsCode::<F>::indexed(4, 2, true);
    let encoder = code.coefficient_encoder();
    let mut ws = encoder.encoder_workspace().unwrap();
    let mut codewords = Vec::new();
    for a in 0..3 {
        for b in 0..3 {
            let mut word = vec![elem::<F>(0); 4];
            encoder
                .encode_into(&[elem::<F>(a), elem::<F>(b)], &mut word, &mut ws)
                .unwrap();
            codewords.push(word);
        }
    }
    for value in 0..81 {
        let mut v = value;
        let received: Vec<_> = (0..4)
            .map(|_| {
                let x = elem::<F>(v % 3);
                v /= 3;
                x
            })
            .collect();
        for mask in 0u8..16 {
            let erased: Vec<_> = (0..4).filter(|&i| mask & (1 << i) != 0).collect();
            if erased.len() > 2 {
                continue;
            }
            let radius = (2 - erased.len()) / 2;
            let expected = codewords.iter().find(|word| {
                word.iter()
                    .zip(&received)
                    .enumerate()
                    .filter(|(i, (a, b))| mask & (1 << i) == 0 && a != b)
                    .count()
                    <= radius
            });
            let mut out = vec![elem::<F>(2); 4];
            let before = out.clone();
            match (
                expected,
                code.decode_into(&received, &erased, &mut out, &mut ws),
            ) {
                (Some(expected), Ok(_)) => assert_eq!(&out, expected),
                (None, Err(_)) => assert_eq!(out, before),
                (expected, result) => panic!(
                    "received={received:?} erased={erased:?} expected={expected:?}, got {result:?}"
                ),
            }
        }
    }
}

#[test]
fn zero_full_and_singleton_message_endpoints() {
    type F = FiniteField<2, 1>;
    let code = GrsCode::<F>::indexed(3, 1, true);
    let mut ws = UniqueDecoder::decode_workspace(&code).unwrap();
    let one = Elem::<F>::ONE;
    let zero = Elem::<F>::ZERO;
    for received in [[zero, one, one], [one, zero, one], [one, one, zero]] {
        let mut out = [zero; 3];
        code.decode_into(&received, &[], &mut out, &mut ws).unwrap();
        assert_eq!(out, [one; 3]);
    }
    type G = FiniteField<7, 1>;
    for extended in [false, true] {
        let full = GrsCode::<G>::indexed(4, 4, extended);
        let mut ws = UniqueDecoder::decode_workspace(&full).unwrap();
        let word = [elem::<G>(2); 4];
        let mut out = [elem::<G>(6); 4];
        full.decode_into(&word, &[], &mut out, &mut ws).unwrap();
        assert_eq!(out, word);
        assert!(matches!(
            full.decode_into(&word, &[0], &mut out, &mut ws),
            Err(Error::InsufficientObservations { .. })
        ));
        assert_eq!(out, word);
        let singleton = GrsCode::<G>::indexed(1, 1, extended);
        let mut ws = UniqueDecoder::decode_workspace(&singleton).unwrap();
        let mut out = [elem::<G>(0)];
        singleton
            .decode_into(&[elem::<G>(3)], &[], &mut out, &mut ws)
            .unwrap();
        assert_eq!(out, [elem::<G>(3)]);
    }
}

#[test]
fn exhaustive_quaternary_projective_repetition_ball() {
    type F = FiniteField<2, 2, fgf::binary::Polynomial<7>>;
    let code = GrsCode::<F>::indexed(5, 1, true);
    let mut ws = UniqueDecoder::decode_workspace(&code).unwrap();
    for mut index in 0u128..1024 {
        let received: Vec<_> = (0..5)
            .map(|_| {
                let x = elem::<F>(index % 4);
                index /= 4;
                x
            })
            .collect();
        let expected = (0..4)
            .map(elem::<F>)
            .find(|x| received.iter().filter(|&&y| y != *x).count() <= 2);
        let mut out = vec![Elem::<F>::ZERO; 5];
        let before = out.clone();
        match (
            expected,
            code.decode_into(&received, &[], &mut out, &mut ws),
        ) {
            (Some(x), Ok(_)) => assert_eq!(out, vec![x; 5]),
            (None, Err(_)) => assert_eq!(out, before),
            (expected, result) => {
                panic!("received={received:?}: expected={expected:?}, got {result:?}")
            }
        }
    }
}
