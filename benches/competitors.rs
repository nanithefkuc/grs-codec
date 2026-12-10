//! In-process competitor benchmarks (`B4`) against non-copyleft Rust crates:
//! - `GF(2^8)` error correction (`RS(255, 223)`): `key-equation-engine` &
//!   `grs-codec` vs `gf256::rs::rs255w223` (BSD-3-Clause) and `reed-solomon` (MIT).
//! - `GF(2^8)` shard erasure coding: `grs-codec::<Gf256>` vs
//!   `reed-solomon-turbo` (MIT/Apache-2.0) and `reed-solomon-erasure::galois_8` (MIT).
//! - `GF(2^16)` shard erasure coding: `grs-codec::<Gf16>` vs
//!   `reed-solomon-simd` (MIT, Leopard-RS) and `reed-solomon-erasure::galois_16` (MIT).

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::{
    Elem, FieldBuffer, FiniteField,
    binary::{Polynomial, RS, Rijndael16},
    extension::Extension,
};
use grs_codec::{
    batch::{BatchWorkspace, ShardEncoder},
    code::GrsCode,
};
use key_equation_engine::{
    decoder::Decoder as KeyEqDecoder, keyeq::BerlekampMassey, params::RsParams,
};
use linear_code::{code::Encoder, decode::UniqueDecoder};

type Gf256 = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

/// Pack a field-element word into the byte layout `key-equation-engine` reads
/// (byte `i` is the coefficient of `x^i`).
fn pack_gf256(word: &[Elem<Gf256>]) -> Vec<u8> {
    let mut bytes = vec![0u8; word.len() * Gf256::BYTES];
    fgf::ops::pack::<Gf256>(&mut bytes, word);
    bytes
}

fn corrupt_bytes(clean: &[u8], positions: &[usize], mag: fn(usize) -> u8) -> Vec<u8> {
    let mut word = clean.to_vec();
    for (i, &pos) in positions.iter().enumerate() {
        word[pos] ^= mag(i);
    }
    word
}

fn corrupt_elems(
    clean: &[Elem<Gf256>],
    positions: &[usize],
    mag: fn(usize) -> u8,
) -> Vec<Elem<Gf256>> {
    let mut word = clean.to_vec();
    for (i, &pos) in positions.iter().enumerate() {
        word[pos] += Elem::<Gf256>::from_raw(mag(i));
    }
    word
}

fn bench_rs255_223_error_correction(c: &mut Criterion) {
    let (n, k, ecc) = (255usize, 223usize, 32usize);
    let msg_bytes: Vec<u8> = (0..k).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    let message: Vec<Elem<Gf256>> = msg_bytes
        .iter()
        .map(|&b| Gf256::decode(core::slice::from_ref(&b)))
        .collect();
    let pos_8err = [0usize, 17, 53, 99, 141, 180, 220, 254];
    let pos_16err: Vec<usize> = (0..16).map(|i| i * 15).collect();
    let mag_8err: fn(usize) -> u8 = |_| 0x5A;
    let mag_16err: fn(usize) -> u8 = |i| (i as u8) + 1;

    // Every decoder corrects the same error pattern on a real, nonzero
    // codeword of its own code; a zero codeword lets interpolation-based
    // decoders skip work and is not representative.
    // 1. key-equation-engine (narrow-sense cyclic RS, b = 0). Its codeword is
    //    the polynomial-coordinate cyclic GRS codeword with roots α^0..α^31.
    let params = RsParams::<Gf256>::new(n, k, 0);
    let keyeq_dec = KeyEqDecoder::new(params, BerlekampMassey);
    let mut keyeq_scratch = keyeq_dec.scratch().unwrap();
    let cyclic = GrsCode::<Gf256>::cyclic(n, k, Elem::<Gf256>::GENERATOR, 0).unwrap();
    let mut cyclic_ws = cyclic.workspace().unwrap();
    let mut cyclic_word = vec![Elem::<Gf256>::ZERO; n];
    cyclic
        .coefficient_encoder()
        .encode_into(&message, &mut cyclic_word, &mut cyclic_ws)
        .unwrap();
    let keyeq_clean = pack_gf256(&cyclic_word);
    assert!(
        keyeq_dec
            .syndromes_into(&keyeq_clean, &mut keyeq_scratch)
            .unwrap()
            .iter()
            .all(|s| s.is_zero()),
        "key-equation-engine reference word is not a codeword"
    );
    let keyeq_8err = corrupt_bytes(&keyeq_clean, &pos_8err, mag_8err);
    let keyeq_16err = corrupt_bytes(&keyeq_clean, &pos_16err, mag_16err);

    // 2. grs-codec (arbitrary indexed support, Gao decoder).
    let grs_code = GrsCode::<Gf256>::indexed(n, k, false);
    let mut grs_ws = grs_code.workspace().unwrap();
    let mut grs_cw = vec![Elem::<Gf256>::ZERO; n];
    grs_code
        .coefficient_encoder()
        .encode_into(&message, &mut grs_cw, &mut grs_ws)
        .unwrap();
    let grs_8err = corrupt_elems(&grs_cw, &pos_8err, mag_8err);
    let grs_16err = corrupt_elems(&grs_cw, &pos_16err, mag_16err);
    let mut grs_out = vec![Elem::<Gf256>::ZERO; n];

    // 3. reed-solomon 0.2.1 and 4. gf256 rs255w223, each on its own codeword.
    let rs_enc = reed_solomon::Encoder::new(ecc);
    let rs_dec = reed_solomon::Decoder::new(ecc);
    let rs_cw = rs_enc.encode(&msg_bytes);
    let rs_8err = corrupt_bytes(&rs_cw[..], &pos_8err, mag_8err);
    let rs_16err = corrupt_bytes(&rs_cw[..], &pos_16err, mag_16err);

    let mut gf256_cw = msg_bytes.clone();
    gf256_cw.resize(n, 0);
    gf256::rs::rs255w223::encode(&mut gf256_cw);
    let gf256_8err = corrupt_bytes(&gf256_cw, &pos_8err, mag_8err);
    let gf256_16err = corrupt_bytes(&gf256_cw, &pos_16err, mag_16err);

    // Correctness check before timing.
    for corrupted in [&keyeq_8err, &keyeq_16err] {
        let mut buf = corrupted.clone();
        keyeq_dec.decode_into(&mut buf, &mut keyeq_scratch).unwrap();
        assert_eq!(buf, keyeq_clean);
    }
    for corrupted in [&grs_8err, &grs_16err] {
        grs_code
            .decode_into(corrupted, &[], &mut grs_out, &mut grs_ws)
            .unwrap();
        assert_eq!(grs_out, grs_cw);
    }
    for corrupted in [&rs_8err, &rs_16err] {
        assert_eq!(&rs_dec.correct(corrupted, None).unwrap()[..], &rs_cw[..]);
    }
    for corrupted in [&gf256_8err, &gf256_16err] {
        let mut buf = corrupted.clone();
        gf256::rs::rs255w223::correct_errors(&mut buf).unwrap();
        assert_eq!(buf, gf256_cw);
    }

    let mut work = vec![0u8; n];
    for (label, keyeq_err, grs_err, gf256_err, rs_err) in [
        ("8err", &keyeq_8err, &grs_8err, &gf256_8err, &rs_8err),
        ("16err", &keyeq_16err, &grs_16err, &gf256_16err, &rs_16err),
    ] {
        let mut group = c.benchmark_group(format!("gf256_rs255_223_{label}"));
        group.bench_function("key_equation_engine_bm", |b| {
            b.iter(|| {
                work.copy_from_slice(black_box(keyeq_err));
                keyeq_dec
                    .decode_into(&mut work, &mut keyeq_scratch)
                    .unwrap();
                black_box(&work);
            });
        });
        group.bench_function("grs_codec_arbitrary", |b| {
            b.iter(|| {
                grs_code
                    .decode_into(black_box(grs_err), &[], &mut grs_out, &mut grs_ws)
                    .unwrap();
                black_box(&grs_out);
            });
        });
        group.bench_function("gf256_rs255w223", |b| {
            b.iter(|| {
                work.copy_from_slice(black_box(gf256_err));
                gf256::rs::rs255w223::correct_errors(&mut work).unwrap();
                black_box(&work);
            });
        });
        group.bench_function("reed_solomon_0_2_1", |b| {
            b.iter(|| {
                black_box(rs_dec.correct(black_box(rs_err), None).unwrap());
            });
        });
        group.finish();
    }
}

fn bench_shards_gf256_case(
    c: &mut Criterion,
    label: &str,
    k: usize,
    m: usize,
    shard_bytes: usize,
    with_rse: bool,
) {
    let n = k + m;
    let sources: Vec<Vec<u8>> = (0..k)
        .map(|r| {
            (0..shard_bytes)
                .map(|col| ((r * 31 + col * 17 + 1) & 0xFF) as u8)
                .collect()
        })
        .collect();
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    // 1. grs-codec::<Gf256>
    let grs_code = GrsCode::<Gf256>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let grs_sys = grs_code.systematic(&info).unwrap();
    let grs_shard = ShardEncoder::new_binary(&grs_sys).unwrap();
    let mut grs_encoded: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    {
        let mut refs: Vec<&mut [u8]> = grs_encoded.iter_mut().map(Vec::as_mut_slice).collect();
        grs_shard.encode_into(&source_refs, &mut refs);
    }
    let erased: Vec<usize> = (0..m).collect();
    let grs_plan = grs_code.recovery_plan(&erased, false).unwrap();
    let mut grs_batch_ws = BatchWorkspace::new_binary(&grs_code).unwrap();
    let grs_recv_refs: Vec<&[u8]> = grs_encoded.iter().map(Vec::as_slice).collect();
    let mut grs_out: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    {
        let mut refs: Vec<&mut [u8]> = grs_out.iter_mut().map(Vec::as_mut_slice).collect();
        grs_plan
            .recover_shards_into(&grs_recv_refs, &mut refs, &mut grs_batch_ws)
            .unwrap();
        assert_eq!(grs_out, grs_encoded);
    }

    // 2. reed-solomon-turbo (0.1.1, MIT/Apache-2.0)
    let rst = reed_solomon_turbo::ReedSolomon::new(k, m).unwrap();
    let mut rst_shards: Vec<Vec<u8>> = sources.clone();
    rst_shards.extend((0..m).map(|_| vec![0u8; shard_bytes]));
    rst.encode(&mut rst_shards).unwrap();
    let mut rst_rec: Vec<(Vec<u8>, bool)> = rst_shards.iter().cloned().map(|s| (s, true)).collect();

    // 3. reed-solomon-erasure::galois_8 (6.0.0, MIT, simd-accel); quadratic,
    //    so omitted from wide geometries.
    let mut rse = with_rse.then(|| {
        let rse = reed_solomon_erasure::galois_8::ReedSolomon::new(k, m).unwrap();
        let mut shards: Vec<Vec<u8>> = sources.clone();
        shards.extend((0..m).map(|_| vec![0u8; shard_bytes]));
        rse.encode(&mut shards).unwrap();
        (rse, shards)
    });

    let mut enc_group = c.benchmark_group(format!("gf256_shard_encode_{label}"));
    let mut grs_out_refs: Vec<&mut [u8]> = grs_out.iter_mut().map(Vec::as_mut_slice).collect();
    enc_group.bench_function("grs_codec_full", |b| {
        b.iter(|| {
            grs_shard.encode_into(black_box(&source_refs), &mut grs_out_refs);
            black_box(&grs_out_refs);
        });
    });
    let mut grs_parity_slab = vec![0u8; m * shard_bytes];
    enc_group.bench_function("grs_codec_parity", |b| {
        b.iter(|| {
            grs_shard.encode_parity_contiguous_into(
                black_box(&source_refs),
                black_box(&mut grs_parity_slab),
            );
            black_box(&grs_parity_slab);
        });
    });
    enc_group.bench_function("reed_solomon_turbo", |b| {
        b.iter(|| {
            rst.encode(black_box(&mut rst_shards)).unwrap();
            black_box(&rst_shards);
        });
    });
    if let Some((rse, rse_shards)) = rse.as_mut() {
        enc_group.bench_function("reed_solomon_erasure_g8", |b| {
            b.iter(|| {
                rse.encode(black_box(&mut *rse_shards)).unwrap();
                black_box(&rse_shards);
            });
        });
    }
    enc_group.finish();

    let mut rec_group = c.benchmark_group(format!("gf256_shard_recover_{label}"));
    rec_group.bench_function("grs_codec_full", |b| {
        b.iter(|| {
            grs_plan
                .recover_shards_into(
                    black_box(&grs_recv_refs),
                    &mut grs_out_refs,
                    &mut grs_batch_ws,
                )
                .unwrap();
            black_box(&grs_out_refs);
        });
    });
    let mut grs_missing_slab = vec![0u8; m * shard_bytes];
    rec_group.bench_function("grs_codec_missing", |b| {
        b.iter(|| {
            grs_plan
                .recover_missing_contiguous_into(
                    black_box(&grs_recv_refs),
                    black_box(&mut grs_missing_slab),
                    &mut grs_batch_ws,
                )
                .unwrap();
            black_box(&grs_missing_slab);
        });
    });
    rec_group.bench_function("reed_solomon_turbo", |b| {
        b.iter(|| {
            for item in rst_rec.iter_mut().take(m) {
                item.1 = false;
            }
            rst.reconstruct(black_box(&mut rst_rec)).unwrap();
            black_box(&rst_rec);
        });
    });
    if let Some((rse, rse_shards)) = &rse {
        let mut rse_opt: Vec<Option<Vec<u8>>> = rse_shards.iter().cloned().map(Some).collect();
        rec_group.bench_function("reed_solomon_erasure_g8", |b| {
            b.iter(|| {
                for slot in rse_opt.iter_mut().take(m) {
                    *slot = None;
                }
                rse.reconstruct(&mut rse_opt).unwrap();
                black_box(&rse_opt);
            });
        });
    }
    rec_group.finish();
}

fn bench_shards_gf16_case(
    c: &mut Criterion,
    label: &str,
    k: usize,
    m: usize,
    shard_bytes: usize,
    with_rse: bool,
) {
    assert_eq!(shard_bytes % 2, 0);
    let n = k + m;
    let sources: Vec<Vec<u8>> = (0..k)
        .map(|r| {
            (0..shard_bytes)
                .map(|col| ((r * 31 + col * 17 + 1) & 0xFF) as u8)
                .collect()
        })
        .collect();
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    // 1. grs-codec::<Gf16>
    let grs_code = GrsCode::<Gf16>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let grs_sys = grs_code.systematic(&info).unwrap();
    let grs_shard = ShardEncoder::new_binary(&grs_sys).unwrap();
    let mut grs_encoded: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    {
        let mut refs: Vec<&mut [u8]> = grs_encoded.iter_mut().map(Vec::as_mut_slice).collect();
        grs_shard.encode_into(&source_refs, &mut refs);
    }
    let erased: Vec<usize> = (0..m).collect();
    let grs_plan = grs_code.recovery_plan(&erased, false).unwrap();
    let mut grs_batch_ws = BatchWorkspace::new_binary(&grs_code).unwrap();
    let grs_recv_refs: Vec<&[u8]> = grs_encoded.iter().map(Vec::as_slice).collect();
    let mut grs_out: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    {
        let mut refs: Vec<&mut [u8]> = grs_out.iter_mut().map(Vec::as_mut_slice).collect();
        grs_plan
            .recover_shards_into(&grs_recv_refs, &mut refs, &mut grs_batch_ws)
            .unwrap();
        assert_eq!(grs_out, grs_encoded);
    }

    // 2. reed-solomon-simd (3.1.0, MIT, Leopard-RS over GF(2^16))
    let mut rss_enc = reed_solomon_simd::ReedSolomonEncoder::new(k, m, shard_bytes).unwrap();
    let mut rss_dec = reed_solomon_simd::ReedSolomonDecoder::new(k, m, shard_bytes).unwrap();
    for s in &sources {
        rss_enc.add_original_shard(s).unwrap();
    }
    let rss_parity: Vec<Vec<u8>> = rss_enc
        .encode()
        .unwrap()
        .recovery_iter()
        .map(|s| s.to_vec())
        .collect();

    // 3. reed-solomon-erasure::galois_16 (6.0.0, MIT, simd-accel); quadratic,
    //    so omitted from wide geometries.
    let mut rse = with_rse.then(|| {
        let rse = reed_solomon_erasure::galois_16::ReedSolomon::new(k, m).unwrap();
        let mut shards: Vec<Vec<[u8; 2]>> = sources
            .iter()
            .map(|s| s.as_chunks::<2>().0.to_vec())
            .collect();
        shards.extend((0..m).map(|_| vec![[0u8; 2]; shard_bytes / 2]));
        rse.encode(&mut shards).unwrap();
        (rse, shards)
    });

    let mut enc_group = c.benchmark_group(format!("gf16_shard_encode_{label}"));
    let mut grs_out_refs: Vec<&mut [u8]> = grs_out.iter_mut().map(Vec::as_mut_slice).collect();
    enc_group.bench_function("grs_codec_gf16_full", |b| {
        b.iter(|| {
            grs_shard.encode_into(black_box(&source_refs), &mut grs_out_refs);
            black_box(&grs_out_refs);
        });
    });
    let mut grs_parity_slab = vec![0u8; m * shard_bytes];
    enc_group.bench_function("grs_codec_gf16_parity", |b| {
        b.iter(|| {
            grs_shard.encode_parity_contiguous_into(
                black_box(&source_refs),
                black_box(&mut grs_parity_slab),
            );
            black_box(&grs_parity_slab);
        });
    });
    enc_group.bench_function("reed_solomon_simd_leopard", |b| {
        b.iter(|| {
            for s in black_box(&sources) {
                rss_enc.add_original_shard(s).unwrap();
            }
            let res = rss_enc.encode().unwrap();
            black_box(res.recovery_iter().count());
        });
    });
    if let Some((rse, rse_shards)) = rse.as_mut() {
        enc_group.bench_function("reed_solomon_erasure_g16", |b| {
            b.iter(|| {
                rse.encode(black_box(&mut *rse_shards)).unwrap();
                black_box(&rse_shards);
            });
        });
    }
    enc_group.finish();

    let mut rec_group = c.benchmark_group(format!("gf16_shard_recover_{label}"));
    rec_group.bench_function("grs_codec_gf16_full", |b| {
        b.iter(|| {
            grs_plan
                .recover_shards_into(
                    black_box(&grs_recv_refs),
                    &mut grs_out_refs,
                    &mut grs_batch_ws,
                )
                .unwrap();
            black_box(&grs_out_refs);
        });
    });
    let mut grs_missing_slab = vec![0u8; m * shard_bytes];
    rec_group.bench_function("grs_codec_gf16_missing", |b| {
        b.iter(|| {
            grs_plan
                .recover_missing_contiguous_into(
                    black_box(&grs_recv_refs),
                    black_box(&mut grs_missing_slab),
                    &mut grs_batch_ws,
                )
                .unwrap();
            black_box(&grs_missing_slab);
        });
    });
    rec_group.bench_function("reed_solomon_simd_leopard", |b| {
        b.iter(|| {
            for (idx, source) in sources.iter().enumerate().take(k).skip(m) {
                rss_dec.add_original_shard(idx, black_box(source)).unwrap();
            }
            for (idx, parity) in rss_parity.iter().enumerate().take(m) {
                rss_dec.add_recovery_shard(idx, black_box(parity)).unwrap();
            }
            let res = rss_dec.decode().unwrap();
            black_box(res.restored_original_iter().count());
        });
    });
    if let Some((rse, rse_shards)) = &rse {
        let mut rse_opt: Vec<Option<Vec<[u8; 2]>>> = rse_shards.iter().cloned().map(Some).collect();
        rec_group.bench_function("reed_solomon_erasure_g16", |b| {
            b.iter(|| {
                for slot in rse_opt.iter_mut().take(m) {
                    *slot = None;
                }
                rse.reconstruct(&mut rse_opt).unwrap();
                black_box(&rse_opt);
            });
        });
    }
    rec_group.finish();
}

fn bench_shards(c: &mut Criterion) {
    bench_shards_gf256_case(c, "20_16_1024B", 16, 4, 1024, true);
    bench_shards_gf256_case(c, "40_32_4096B", 32, 8, 4096, true);
    bench_shards_gf256_case(c, "192_128_4096B", 128, 64, 4096, true);
    bench_shards_gf16_case(c, "20_16_1024B", 16, 4, 1024, true);
    bench_shards_gf16_case(c, "40_32_4096B", 32, 8, 4096, true);
    bench_shards_gf16_case(c, "256_128_4096B", 128, 128, 4096, false);
    bench_shards_gf16_case(c, "2048_1024_1024B", 1024, 1024, 1024, false);
}

criterion_group!(benches, bench_rs255_223_error_correction, bench_shards);
criterion_main!(benches);
