//! Benchmarks for `grs-codec` scalar and shard operations.

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use fgf::{
    Elem, FieldBuffer, FieldElem, FiniteField,
    binary::{Polynomial, RS, Rijndael16},
    extension::Extension,
    prime::{Goldilocks, Mersenne31},
};
use grs_codec::{
    batch::{BatchWorkspace, ColumnStatus, ShardEncoder},
    code::GrsCode,
};
use linear_code::{
    code::{Encoder, Membership},
    decode::UniqueDecoder,
};

type Gf256 = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

fn bench_scalar_gf256(c: &mut Criterion) {
    let (n, k) = (255, 223);
    let code = GrsCode::<Gf256>::indexed(n, k, false);
    let coeff_enc = code.coefficient_encoder();
    let info: Vec<usize> = (0..k).collect();
    let sys_enc = code.systematic(&info).unwrap();
    let mut ws = code.workspace().unwrap();

    let message: Vec<Elem<Gf256>> = (0..k)
        .map(|i| Elem::<Gf256>::from_index(((i * 7 + 3) % 255 + 1) as u128).unwrap())
        .collect();
    let mut word = vec![Elem::<Gf256>::ZERO; n];
    coeff_enc.encode_into(&message, &mut word, &mut ws).unwrap();

    let mut received = word.clone();
    for pos in [0, 17, 53, 99, 141, 200, 240, 254] {
        received[pos] += Elem::<Gf256>::ONE;
    }
    let mut decoded = vec![Elem::<Gf256>::ZERO; n];
    let mut extracted = vec![Elem::<Gf256>::ZERO; k];
    let plan = code
        .recovery_plan(&[1, 5, 19, 42, 100, 150, 200, 250], true)
        .unwrap();

    let mut group = c.benchmark_group("grs_scalar_gf256_255_223");
    group.bench_function("encode_coefficient", |b| {
        b.iter(|| {
            coeff_enc
                .encode_into(black_box(&message), &mut word, &mut ws)
                .unwrap();
            black_box(&word);
        });
    });
    group.bench_function("encode_systematic", |b| {
        b.iter(|| {
            sys_enc
                .encode_into(black_box(&message), &mut word, &mut ws)
                .unwrap();
            black_box(&word);
        });
    });
    group.bench_function("contains", |b| {
        b.iter(|| black_box(code.contains(black_box(&word), &mut ws).unwrap()));
    });
    group.bench_function("extract_coefficients", |b| {
        b.iter(|| {
            code.extract_coefficients_into(black_box(&word), &mut extracted, &mut ws)
                .unwrap();
            black_box(&extracted);
        });
    });
    group.bench_function("recover_8_erasures", |b| {
        b.iter(|| {
            plan.recover_into(black_box(&word), &mut decoded, &mut ws)
                .unwrap();
            black_box(&decoded);
        });
    });
    group.bench_function("decode_8_errors", |b| {
        b.iter(|| {
            code.decode_into(black_box(&received), &[], &mut decoded, &mut ws)
                .unwrap();
            black_box(&decoded);
        });
    });
    // Unchanged control case: ErasureDecoder::recover_into with fresh plan.
    group.bench_function("control_extract_systematic", |b| {
        b.iter(|| {
            sys_enc.extract_into(black_box(&word), &mut extracted);
            black_box(&extracted);
        });
    });
    group.finish();
}

fn bench_shards_gf256(c: &mut Criterion) {
    let (n, k) = (20, 16);
    let cols = 1024;
    let code = GrsCode::<Gf256>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let sys_enc = code.systematic(&info).unwrap();
    let shard_enc = ShardEncoder::new(&sys_enc).unwrap();

    let sources: Vec<Vec<u8>> = (0..k)
        .map(|r| {
            (0..cols)
                .map(|c| ((r * 31 + c * 17 + 1) & 0xFF) as u8)
                .collect()
        })
        .collect();
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let mut encoded: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; cols * Gf256::BYTES]).collect();
    {
        let mut out_refs: Vec<&mut [u8]> = encoded.iter_mut().map(Vec::as_mut_slice).collect();
        shard_enc.encode_into(&source_refs, &mut out_refs);
    }

    let erased = [0, 3, 12, 19];
    let plan_unchecked = code.recovery_plan(&erased, false).unwrap();
    let plan_checked = code.recovery_plan(&erased, true).unwrap();
    let received_refs: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let mut out_bufs: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; cols * Gf256::BYTES]).collect();
    let mut batch_ws = BatchWorkspace::new(&code).unwrap();

    // Small-column shard decode (32 columns, 2 errors) so baseline finishes quickly.
    let dec_cols = 32;
    let mut dec_received: Vec<Vec<u8>> = encoded.iter().map(|r| r[..dec_cols].to_vec()).collect();
    for col in 0..dec_cols {
        dec_received[0][col] ^= 1;
        dec_received[5][col] ^= 2;
    }
    let dec_refs: Vec<&[u8]> = dec_received.iter().map(Vec::as_slice).collect();
    let mut dec_out: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; dec_cols]).collect();
    let mut dec_statuses = vec![ColumnStatus::NotProcessed; dec_cols];

    let mut group = c.benchmark_group("grs_shards_gf256_20_16");
    group.bench_function("shard_encode_1024c", |b| {
        b.iter(|| {
            let mut out_refs: Vec<&mut [u8]> = out_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            shard_enc.encode_into(black_box(&source_refs), &mut out_refs);
            black_box(&out_bufs);
        });
    });
    group.bench_function("shard_recover_unchecked_1024c", |b| {
        b.iter(|| {
            let mut out_refs: Vec<&mut [u8]> = out_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            plan_unchecked
                .recover_shards_into(black_box(&received_refs), &mut out_refs, &mut batch_ws)
                .unwrap();
            black_box(&out_bufs);
        });
    });
    group.bench_function("shard_recover_checked_1024c", |b| {
        b.iter(|| {
            let mut out_refs: Vec<&mut [u8]> = out_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            plan_checked
                .recover_shards_into(black_box(&received_refs), &mut out_refs, &mut batch_ws)
                .unwrap();
            black_box(&out_bufs);
        });
    });
    group.bench_function("shard_decode_32c_2err", |b| {
        b.iter(|| {
            let mut out_refs: Vec<&mut [u8]> = dec_out.iter_mut().map(Vec::as_mut_slice).collect();
            code.decode_shards_into(
                black_box(&dec_refs),
                &[],
                &mut out_refs,
                &mut dec_statuses,
                &mut batch_ws,
            )
            .unwrap();
            black_box(&dec_out);
        });
    });
    group.finish();
}

fn bench_plan_for<F: FieldBuffer>(c: &mut Criterion, field_name: &str) {
    for (n, k) in [(40usize, 32usize), (96, 64), (255, 223)] {
        if (n as u128) > F::ORDER {
            continue;
        }
        let code = GrsCode::<F>::indexed(n, k, false);
        let info: Vec<usize> = (0..k).collect();
        let redundancy = n - k;
        let erased: Vec<usize> = (0..redundancy).map(|i| (i * n) / redundancy).collect();
        let plan = code.recovery_plan(&erased, false).unwrap();
        let received: Vec<Vec<u8>> = (0..n)
            .map(|r| {
                let mut buf = vec![0u8; F::BYTES];
                let val = Elem::<F>::from_index(((r * 13 + 1) as u128) % F::ORDER).unwrap();
                F::encode(&mut buf, val);
                buf
            })
            .collect();
        let received_refs: Vec<&[u8]> = received.iter().map(Vec::as_slice).collect();
        let mut out_bufs: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; F::BYTES]).collect();

        let mut group = c.benchmark_group(format!("grs_plan_{field_name}_{n}_{k}"));
        group.bench_function("systematic", |b| {
            b.iter(|| black_box(code.systematic(black_box(&info)).unwrap()));
        });
        group.bench_function("recovery_plan", |b| {
            b.iter(|| black_box(code.recovery_plan(black_box(&erased), false).unwrap()));
        });
        group.bench_function("bind_recovery_cold", |b| {
            b.iter_batched(
                || BatchWorkspace::new(&code).unwrap(),
                |mut ws| {
                    let mut out_refs: Vec<&mut [u8]> =
                        out_bufs.iter_mut().map(Vec::as_mut_slice).collect();
                    plan.recover_shards_into(black_box(&received_refs), &mut out_refs, &mut ws)
                        .unwrap();
                    black_box(&out_bufs);
                },
                BatchSize::SmallInput,
            );
        });
        group.finish();
    }
}

fn bench_plan_construction(c: &mut Criterion) {
    bench_plan_for::<Gf256>(c, "gf256");
    bench_plan_for::<Gf16>(c, "gf16");
    bench_plan_for::<Mersenne31>(c, "mersenne31");
    bench_plan_for::<Goldilocks>(c, "goldilocks");
}

criterion_group!(
    benches,
    bench_scalar_gf256,
    bench_shards_gf256,
    bench_plan_construction
);
criterion_main!(benches);
