use fgf::{Elem, FieldElem, FiniteField};
use grs_codec::code::GrsCode;
use linear_code::code::{Closure, Dimension, Membership};
#[cfg(feature = "matrix")]
use linear_code::code::{Code, Encoder};
type F = FiniteField<3, 1>;
fn e(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).unwrap()
}
fn accepts(code: &Closure<GrsCode<F>>, word: &[Elem<F>]) -> bool {
    match code {
        Closure::Family(code) => code
            .contains(word, &mut Membership::membership_workspace(code).unwrap())
            .unwrap(),
        Closure::Zero(_) => word.iter().all(|x| x.is_zero()),
        Closure::Full(_) => true,
    }
}
fn words(n: usize) -> Vec<Vec<Elem<F>>> {
    (0..3usize.pow(n as u32))
        .map(|mut x| {
            (0..n)
                .map(|_| {
                    let a = e((x % 3) as u128);
                    x /= 3;
                    a
                })
                .collect()
        })
        .collect()
}
#[test]
fn closure_maps_match_subspace_definitions_and_endpoints() {
    let code = GrsCode::<F>::indexed(4, 2, true);
    let parent: Vec<_> = words(4)
        .into_iter()
        .filter(|w| {
            code.contains(w, &mut Membership::membership_workspace(&code).unwrap())
                .unwrap()
        })
        .collect();
    for mask in 0u8..16 {
        let remove: Vec<_> = (0..4).filter(|&i| mask & (1 << i) != 0).collect();
        let keep: Vec<_> = (0..4).filter(|&i| mask & (1 << i) == 0).collect();
        let (shortened, _) = code.shorten(&remove);
        let (punctured, _) = code.puncture(&keep);
        for candidate in words(keep.len()) {
            let puncture_expected = parent
                .iter()
                .any(|w| keep.iter().zip(&candidate).all(|(&i, &x)| w[i] == x));
            let shorten_expected = parent.iter().any(|w| {
                remove.iter().all(|&i| w[i].is_zero())
                    && keep.iter().zip(&candidate).all(|(&i, &x)| w[i] == x)
            });
            assert_eq!(
                accepts(&punctured, &candidate),
                puncture_expected,
                "puncture {keep:?}"
            );
            assert_eq!(
                accepts(&shortened, &candidate),
                shorten_expected,
                "shorten {remove:?}"
            );
        }
    }
    let Closure::Family(dual) = code.dual() else {
        panic!("nontrivial dual")
    };
    assert_eq!(dual.dimension(), 2);
    for word in &parent {
        for candidate in words(4).into_iter().filter(|w| {
            dual.contains(w, &mut Membership::membership_workspace(&dual).unwrap())
                .unwrap()
        }) {
            assert_eq!(
                word.iter()
                    .zip(candidate)
                    .map(|(&a, b)| a * b)
                    .sum::<Elem<F>>(),
                e(0)
            );
        }
    }
    let twice = dual.dual();
    for word in words(4) {
        assert_eq!(accepts(&twice, &word), parent.contains(&word));
    }
    let (permuted, _) = code.permute(&[3, 1, 0, 2]);
    for word in parent {
        let p = vec![word[3], word[1], word[0], word[2]];
        assert!(
            permuted
                .contains(
                    &p,
                    &mut Membership::membership_workspace(&permuted).unwrap()
                )
                .unwrap()
        );
    }
    let full = GrsCode::<F>::indexed(3, 3, true);
    assert!(matches!(full.dual(), Closure::Zero(_)));
}

#[cfg(feature = "matrix")]
#[test]
fn materialized_generator_and_generic_operations_match() {
    type G = FiniteField<7, 1>;
    let code = GrsCode::<G>::indexed(8, 3, true);
    let dense = code.to_dense().unwrap();
    assert_eq!(dense.length(), 8);
    assert_eq!(dense.dimension(), 3);
    let mut word = vec![Elem::<G>::ZERO; 8];
    let enc = code.coefficient_encoder();
    enc.encode_into(
        &[Elem::<G>::ONE; 3],
        &mut word,
        &mut enc.encoder_workspace().unwrap(),
    )
    .unwrap();
    assert!(
        dense
            .contains(
                &word,
                &mut Membership::membership_workspace(&dense).unwrap()
            )
            .unwrap()
    );
}
