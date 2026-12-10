//! In-process native competitor benchmarks (`B4`) for shard erasure coding,
//! on the geometries, data, erasure pattern, and naming of the crate's
//! `benches/competitors.rs`, with `grs-codec` rows from the same process:
//! - `GF(2^8)`: `grs-codec::<Gf256>` vs Intel ISA-L (BSD-3-Clause, system
//!   library, Cauchy generator) and klauspost/reedsolomon (MIT, Go, default
//!   matrix codec).
//! - `GF(2^16)`: `grs-codec::<Gf16>` vs klauspost/reedsolomon with Leopard
//!   GF(2^16). ISA-L has no GF(2^16) codec.
//!
//! Recovery erases the first `n - k` shards, all of them data shards. ISA-L
//! recovers from prepared decode tables (the surviving-row submatrix inverted
//! once per erasure pattern), as `grs-codec` prepares its recovery plan once;
//! klauspost's GF(2^8) matrix codec caches the inverted matrix from its
//! untimed verification reconstruction. klauspost runs one goroutine, and
//! each timed sample is one foreign call that runs all of Criterion's
//! iterations inside Go; the encode rows of every arm write parity only.
//!
//! Every arm checks byte-exact output against the original data before
//! timing. Run one smoke pass with `-- --test`.

use std::hint::black_box;
use std::time::Instant;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::{
    FiniteField,
    binary::{Polynomial, RS, Rijndael16},
    extension::Extension,
};
use grs_codec::{
    batch::{BatchWorkspace, ShardEncoder},
    code::GrsCode,
};
use grs_codec_native_bench::{
    ISAL_VERSION, IsalDecoder, IsalEncoder, KLAUSPOST_VERSION, Klauspost, KlauspostCodec,
    klauspost_cpu_options,
};

type Gf256 = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

fn sources(k: usize, shard_bytes: usize) -> Vec<Vec<u8>> {
    (0..k)
        .map(|r| {
            (0..shard_bytes)
                .map(|col| ((r * 31 + col * 17 + 1) & 0xFF) as u8)
                .collect()
        })
        .collect()
}

fn as_mut_refs(shards: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    shards.iter_mut().map(Vec::as_mut_slice).collect()
}

/// A klauspost codec with its encoded shards and a reconstruction copy,
/// both verified against the original data.
struct KlauspostArm {
    codec: Klauspost,
    encoded: Vec<Vec<u8>>,
    reconstruct: Vec<Vec<u8>>,
}

fn klauspost_arm(sources: &[Vec<u8>], m: usize, codec: KlauspostCodec) -> KlauspostArm {
    let (k, shard_bytes) = (sources.len(), sources[0].len());
    let mut codec = Klauspost::new(k, m, codec);
    let mut encoded = sources.to_vec();
    encoded.extend((0..m).map(|_| vec![0u8; shard_bytes]));
    codec.encode(&mut as_mut_refs(&mut encoded), 1);
    assert!(
        codec.verify(&mut as_mut_refs(&mut encoded)),
        "klauspost/reedsolomon parity does not verify"
    );
    let mut reconstruct = encoded.clone();
    for shard in reconstruct.iter_mut().take(m) {
        shard.fill(0);
    }
    codec.reconstruct_data(&mut as_mut_refs(&mut reconstruct), m, 1);
    assert_eq!(
        reconstruct, encoded,
        "klauspost/reedsolomon reconstruction diverged"
    );
    KlauspostArm {
        codec,
        encoded,
        reconstruct,
    }
}

fn bench_shards_gf256_case(c: &mut Criterion, label: &str, k: usize, m: usize, shard_bytes: usize) {
    let n = k + m;
    let sources = sources(k, shard_bytes);
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    // 1. grs-codec::<Gf256>
    let grs_code = GrsCode::<Gf256>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let grs_sys = grs_code.systematic(&info).unwrap();
    let grs_shard = ShardEncoder::new_binary(&grs_sys).unwrap();
    let mut grs_encoded: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    grs_shard.encode_into(&source_refs, &mut as_mut_refs(&mut grs_encoded));
    let erased: Vec<usize> = (0..m).collect();
    let grs_plan = grs_code.recovery_plan(&erased, false).unwrap();
    let mut grs_batch_ws = BatchWorkspace::new_binary(&grs_code).unwrap();
    let grs_recv_refs: Vec<&[u8]> = grs_encoded.iter().map(Vec::as_slice).collect();
    let mut grs_parity_slab = vec![0u8; m * shard_bytes];
    grs_shard.encode_parity_contiguous_into(&source_refs, &mut grs_parity_slab);
    assert_eq!(grs_parity_slab, grs_encoded[k..].concat());
    let mut grs_missing_slab = vec![0u8; m * shard_bytes];
    grs_plan
        .recover_missing_contiguous_into(&grs_recv_refs, &mut grs_missing_slab, &mut grs_batch_ws)
        .unwrap();
    assert_eq!(grs_missing_slab, sources[..m].concat());

    // 2. Intel ISA-L (system library, BSD-3-Clause)
    let mut isal = IsalEncoder::new(k, m);
    let mut isal_parity: Vec<Vec<u8>> = (0..m).map(|_| vec![0u8; shard_bytes]).collect();
    isal.encode(&source_refs, &mut as_mut_refs(&mut isal_parity));
    let isal_recv_refs: Vec<&[u8]> = source_refs
        .iter()
        .copied()
        .chain(isal_parity.iter().map(Vec::as_slice))
        .collect();
    let mut isal_dec = IsalDecoder::new(&isal, &erased);
    let mut isal_missing: Vec<Vec<u8>> = (0..m).map(|_| vec![0u8; shard_bytes]).collect();
    isal_dec.recover(&isal_recv_refs, &mut as_mut_refs(&mut isal_missing));
    assert_eq!(isal_missing, sources[..m], "ISA-L recovery diverged");

    // 3. klauspost/reedsolomon (Go, MIT), default GF(2^8) matrix codec
    let mut ks = klauspost_arm(&sources, m, KlauspostCodec::Gf256);

    let mut enc_group = c.benchmark_group(format!("gf256_shard_encode_{label}"));
    enc_group.bench_function("grs_codec_parity", |b| {
        b.iter(|| {
            grs_shard.encode_parity_contiguous_into(
                black_box(&source_refs),
                black_box(&mut grs_parity_slab),
            );
            black_box(&grs_parity_slab);
        });
    });
    let mut isal_parity_out: Vec<Vec<u8>> = (0..m).map(|_| vec![0u8; shard_bytes]).collect();
    let mut isal_parity_refs = as_mut_refs(&mut isal_parity_out);
    enc_group.bench_function("isa_l", |b| {
        b.iter(|| {
            isal.encode(black_box(&source_refs), &mut isal_parity_refs);
            black_box(&isal_parity_refs);
        });
    });
    let mut ks_encoded_refs = as_mut_refs(&mut ks.encoded);
    enc_group.bench_function("klauspost_reedsolomon", |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            ks.codec.encode(black_box(&mut ks_encoded_refs), iters);
            start.elapsed()
        });
    });
    enc_group.finish();

    let mut rec_group = c.benchmark_group(format!("gf256_shard_recover_{label}"));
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
    let mut isal_missing_refs = as_mut_refs(&mut isal_missing);
    rec_group.bench_function("isa_l", |b| {
        b.iter(|| {
            isal_dec.recover(black_box(&isal_recv_refs), &mut isal_missing_refs);
            black_box(&isal_missing_refs);
        });
    });
    let mut ks_reconstruct_refs = as_mut_refs(&mut ks.reconstruct);
    rec_group.bench_function("klauspost_reedsolomon", |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            ks.codec
                .reconstruct_data(black_box(&mut ks_reconstruct_refs), m, iters);
            start.elapsed()
        });
    });
    rec_group.finish();
}

fn bench_shards_gf16_case(c: &mut Criterion, label: &str, k: usize, m: usize, shard_bytes: usize) {
    assert_eq!(shard_bytes % 2, 0);
    let n = k + m;
    let sources = sources(k, shard_bytes);
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    // 1. grs-codec::<Gf16>
    let grs_code = GrsCode::<Gf16>::indexed(n, k, false);
    let info: Vec<usize> = (0..k).collect();
    let grs_sys = grs_code.systematic(&info).unwrap();
    let grs_shard = ShardEncoder::new_binary(&grs_sys).unwrap();
    let mut grs_encoded: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    grs_shard.encode_into(&source_refs, &mut as_mut_refs(&mut grs_encoded));
    let erased: Vec<usize> = (0..m).collect();
    let grs_plan = grs_code.recovery_plan(&erased, false).unwrap();
    let mut grs_batch_ws = BatchWorkspace::new_binary(&grs_code).unwrap();
    let grs_recv_refs: Vec<&[u8]> = grs_encoded.iter().map(Vec::as_slice).collect();
    let mut grs_parity_slab = vec![0u8; m * shard_bytes];
    grs_shard.encode_parity_contiguous_into(&source_refs, &mut grs_parity_slab);
    assert_eq!(grs_parity_slab, grs_encoded[k..].concat());
    let mut grs_missing_slab = vec![0u8; m * shard_bytes];
    grs_plan
        .recover_missing_contiguous_into(&grs_recv_refs, &mut grs_missing_slab, &mut grs_batch_ws)
        .unwrap();
    assert_eq!(grs_missing_slab, sources[..m].concat());

    // 2. klauspost/reedsolomon (Go, MIT), Leopard GF(2^16)
    let mut ks = klauspost_arm(&sources, m, KlauspostCodec::LeopardGf16);

    let mut enc_group = c.benchmark_group(format!("gf16_shard_encode_{label}"));
    enc_group.bench_function("grs_codec_gf16_parity", |b| {
        b.iter(|| {
            grs_shard.encode_parity_contiguous_into(
                black_box(&source_refs),
                black_box(&mut grs_parity_slab),
            );
            black_box(&grs_parity_slab);
        });
    });
    let mut ks_encoded_refs = as_mut_refs(&mut ks.encoded);
    enc_group.bench_function("klauspost_reedsolomon_leopard16", |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            ks.codec.encode(black_box(&mut ks_encoded_refs), iters);
            start.elapsed()
        });
    });
    enc_group.finish();

    let mut rec_group = c.benchmark_group(format!("gf16_shard_recover_{label}"));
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
    let mut ks_reconstruct_refs = as_mut_refs(&mut ks.reconstruct);
    rec_group.bench_function("klauspost_reedsolomon_leopard16", |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            ks.codec
                .reconstruct_data(black_box(&mut ks_reconstruct_refs), m, iters);
            start.elapsed()
        });
    });
    rec_group.finish();
}

fn bench_shards(c: &mut Criterion) {
    eprintln!(
        "ISA-L {ISAL_VERSION}; klauspost/reedsolomon {KLAUSPOST_VERSION} (detected: {})",
        klauspost_cpu_options()
    );
    bench_shards_gf256_case(c, "20_16_1024B", 16, 4, 1024);
    bench_shards_gf256_case(c, "40_32_4096B", 32, 8, 4096);
    bench_shards_gf256_case(c, "192_128_4096B", 128, 64, 4096);
    bench_shards_gf16_case(c, "20_16_1024B", 16, 4, 1024);
    bench_shards_gf16_case(c, "40_32_4096B", 32, 8, 4096);
    bench_shards_gf16_case(c, "256_128_4096B", 128, 128, 4096);
    bench_shards_gf16_case(c, "2048_1024_1024B", 1024, 1024, 1024);
}

criterion_group!(benches, bench_shards);
criterion_main!(benches);
