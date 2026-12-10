//! Native erasure-coding competitor adapters used only by the standalone
//! `native_competitors` benchmark harness: Intel ISA-L, linked from the
//! system library, and klauspost/reedsolomon, linked from a Go c-archive
//! built out of `go/`.
//!
//! Every foreign call is confined to the safe wrappers in this file; the
//! benchmark itself contains no `unsafe`.

#![deny(unsafe_code)]

use std::ffi::{c_int, c_uchar};

/// Intel ISA-L version reported by `pkg-config` at build time.
pub const ISAL_VERSION: &str = env!("GRS_NATIVE_BENCH_ISAL_VERSION");

/// klauspost/reedsolomon release pinned in `go/go.mod`.
pub const KLAUSPOST_VERSION: &str = env!("GRS_NATIVE_BENCH_KLAUSPOST_VERSION");

/// Bytes of ISA-L multiplication table per generator coefficient.
const ISAL_TABLE_BYTES: usize = 32;

/// Largest shard count of ISA-L's GF(2^8) Cauchy generator.
const ISAL_MAX_SHARDS: usize = 256;

// SAFETY:
// SIGNATURE
// SINCE: each declaration transcribes its prototype in ISA-L's
//        `isa-l/erasure_code.h` (`int` as `c_int`, `unsigned char *` as
//        `*mut c_uchar`, `unsigned char **` as `*mut *mut c_uchar`).
// THUS: every call below uses the library's exact C ABI.
#[allow(unsafe_code)]
unsafe extern "C" {
    fn gf_gen_cauchy1_matrix(a: *mut c_uchar, m: c_int, k: c_int);
    fn gf_invert_matrix(input: *mut c_uchar, output: *mut c_uchar, n: c_int) -> c_int;
    fn ec_init_tables(k: c_int, rows: c_int, a: *mut c_uchar, gftbls: *mut c_uchar);
    fn ec_encode_data(
        len: c_int,
        k: c_int,
        rows: c_int,
        gftbls: *mut c_uchar,
        data: *mut *mut c_uchar,
        coding: *mut *mut c_uchar,
    );
}

// SAFETY:
// SIGNATURE
// SINCE: each declaration matches the cgo-generated prototype of the
//        `//export` function of the same name in `go/main.go`
//        (`C.uintptr_t` as `usize`, `**C.uint8_t` as `*mut *mut u8`,
//        `C.size_t` as `usize`, `C.uint64_t` as `u64`, `C.int` as `c_int`).
// THUS: every call below uses the archive's exact C ABI.
#[allow(unsafe_code)]
unsafe extern "C" {
    fn grs_klauspost_new(data: c_int, parity: c_int, leopard16: c_int) -> usize;
    fn grs_klauspost_free(handle: usize);
    fn grs_klauspost_encode(
        handle: usize,
        shards: *mut *mut u8,
        shard_len: usize,
        iterations: u64,
    ) -> c_int;
    fn grs_klauspost_verify(handle: usize, shards: *mut *mut u8, shard_len: usize) -> c_int;
    fn grs_klauspost_reconstruct_data(
        handle: usize,
        shards: *mut *mut u8,
        shard_len: usize,
        erased: c_int,
        iterations: u64,
    ) -> c_int;
    fn grs_klauspost_cpu_options(buf: *mut u8, capacity: usize) -> usize;
}

fn to_c_int(value: usize, what: &str) -> c_int {
    c_int::try_from(value).unwrap_or_else(|_| panic!("{what} {value} exceeds the C int range"))
}

/// Expand `rows × k` generator coefficients into ISA-L multiplication tables.
#[allow(unsafe_code)]
fn isal_tables(k: usize, rows: usize, coefficients: &[u8]) -> Vec<u8> {
    assert_eq!(
        coefficients.len(),
        rows * k,
        "ISA-L tables: coefficient count"
    );
    let mut coefficients = coefficients.to_vec();
    let mut tables = vec![0u8; ISAL_TABLE_BYTES * k * rows];
    let (k, rows) = (to_c_int(k, "ISA-L k"), to_c_int(rows, "ISA-L rows"));
    // SAFETY:
    // MEMORY VALIDITY
    // SINCE: `coefficients` holds exactly `rows * k` bytes (assert above) and
    //        `tables` was allocated with `32 * k * rows` bytes, the sizes
    //        `ec_init_tables` reads and writes per its header contract.
    // THUS: every access stays inside two live, initialized allocations.
    //
    // ALIASING
    // SINCE: both buffers are local `Vec`s owned by this frame, and the
    //        coefficients were copied out of the caller's shared borrow.
    // THUS: the call writes through no pointer that aliases a live borrow.
    unsafe { ec_init_tables(k, rows, coefficients.as_mut_ptr(), tables.as_mut_ptr()) };
    tables
}

/// Invert an `n × n` GF(2^8) matrix; `None` when it is singular.
#[allow(unsafe_code)]
fn isal_invert(mut matrix: Vec<u8>, n: usize) -> Option<Vec<u8>> {
    assert_eq!(matrix.len(), n * n, "ISA-L inversion: matrix size");
    let mut inverse = vec![0u8; n * n];
    let order = to_c_int(n, "ISA-L matrix order");
    // SAFETY:
    // MEMORY VALIDITY
    // SINCE: `matrix` (assert above) and `inverse` each hold exactly `n * n`
    //        bytes, the span `gf_invert_matrix` reads, destroys, and writes.
    // THUS: every access stays inside two live, initialized allocations.
    //
    // ALIASING
    // SINCE: both buffers are distinct `Vec`s owned by this frame.
    // THUS: the in-place destruction of `matrix` and the writes to `inverse`
    //       never overlap each other or any caller borrow.
    let status = unsafe { gf_invert_matrix(matrix.as_mut_ptr(), inverse.as_mut_ptr(), order) };
    (status == 0).then_some(inverse)
}

/// Pointer tables handed to `ec_encode_data`, rebuilt from fresh borrows on
/// every call so no pointer outlives the borrow it came from. Capacity is
/// reserved at construction, so the tables are refilled in place.
struct IsalPointers {
    sources: Vec<*mut c_uchar>,
    outputs: Vec<*mut c_uchar>,
}

impl IsalPointers {
    fn with_capacity(sources: usize, outputs: usize) -> Self {
        Self {
            sources: Vec::with_capacity(sources),
            outputs: Vec::with_capacity(outputs),
        }
    }

    /// Run `ec_encode_data`: apply the `outputs.len() × k` matrix expanded
    /// into `tables` to the `k` `sources`, writing every output shard.
    #[allow(unsafe_code)]
    fn encode_data<'a>(
        &mut self,
        tables: &[u8],
        k: usize,
        sources: impl IntoIterator<Item = &'a [u8]>,
        outputs: &mut [&mut [u8]],
    ) {
        let rows = outputs.len();
        assert!(rows > 0, "ISA-L encode: no output shards");
        assert_eq!(
            tables.len(),
            ISAL_TABLE_BYTES * k * rows,
            "ISA-L encode: table size"
        );
        let len = outputs[0].len();
        self.sources.clear();
        for source in sources {
            assert_eq!(source.len(), len, "ISA-L encode: source shard length");
            self.sources.push(source.as_ptr().cast_mut());
        }
        assert_eq!(self.sources.len(), k, "ISA-L encode: source shard count");
        self.outputs.clear();
        for output in outputs.iter_mut() {
            assert_eq!(output.len(), len, "ISA-L encode: output shard length");
            self.outputs.push(output.as_mut_ptr());
        }
        let c_len = to_c_int(len, "ISA-L shard length");
        let (c_k, c_rows) = (to_c_int(k, "ISA-L k"), to_c_int(rows, "ISA-L rows"));
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `self.sources` holds exactly `k` pointers and `self.outputs`
        //        exactly `rows` pointers (assert and loop above), each taken
        //        from a live slice of exactly `len` bytes (per-shard asserts),
        //        and `tables` holds `32 * k * rows` bytes (assert above).
        // THUS: `ec_encode_data` reads `len` bytes from each source, reads
        //       the whole table, and writes `len` bytes to each output, all
        //       inside live, initialized buffers.
        //
        // ALIASING
        // SINCE: the output pointers come from the distinct `&mut [u8]`
        //        elements of `outputs`, which the borrow checker keeps
        //        pairwise disjoint and disjoint from the shared source slices
        //        and `tables` borrowed alongside them; the header documents
        //        `data` and `gftbls` as inputs only.
        // THUS: the library writes only through exclusive output pointers,
        //       and the `cast_mut` source and table pointers are never
        //       written through.
        //
        // CPU FEATURES
        // SINCE: `ec_encode_data` selects its instruction-set variant from
        //        CPUID at runtime (header contract).
        // THUS: the call carries no instruction-set precondition.
        unsafe {
            ec_encode_data(
                c_len,
                c_k,
                c_rows,
                tables.as_ptr().cast_mut(),
                self.sources.as_mut_ptr(),
                self.outputs.as_mut_ptr(),
            );
        }
    }
}

/// Intel ISA-L systematic GF(2^8) encoder over the library's Cauchy
/// generator (`gf_gen_cauchy1_matrix`), with encode tables prepared once.
pub struct IsalEncoder {
    k: usize,
    m: usize,
    /// `(k + m) × k` generator: identity over the Cauchy parity rows.
    matrix: Vec<u8>,
    tables: Vec<u8>,
    pointers: IsalPointers,
}

impl IsalEncoder {
    /// Prepare the `k` data, `m` parity Cauchy code.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn new(k: usize, m: usize) -> Self {
        let n = k + m;
        assert!(
            k > 0 && m > 0 && n <= ISAL_MAX_SHARDS,
            "ISA-L Cauchy code: need k > 0, m > 0, k + m <= {ISAL_MAX_SHARDS} (k = {k}, m = {m})"
        );
        let mut matrix = vec![0u8; n * k];
        let (c_n, c_k) = (to_c_int(n, "ISA-L n"), to_c_int(k, "ISA-L k"));
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `matrix` was allocated with `n * k` bytes, the `[m x k]`
        //        span the header documents for `gf_gen_cauchy1_matrix(a, m, k)`
        //        called with `m = n`; `n <= 256` (assert above) keeps the
        //        generator inside its defined range.
        // THUS: the call writes only inside the live `matrix` allocation.
        //
        // ALIASING
        // SINCE: `matrix` is a `Vec` owned by this frame with no outstanding
        //        borrow.
        // THUS: the writes alias nothing.
        unsafe { gf_gen_cauchy1_matrix(matrix.as_mut_ptr(), c_n, c_k) };
        let tables = isal_tables(k, m, &matrix[k * k..]);
        Self {
            k,
            m,
            matrix,
            tables,
            pointers: IsalPointers::with_capacity(k, m),
        }
    }

    /// Write the `m` parity shards of the `k` equal-length `sources`.
    pub fn encode(&mut self, sources: &[&[u8]], parity: &mut [&mut [u8]]) {
        assert_eq!(sources.len(), self.k, "ISA-L encode: source shard count");
        assert_eq!(parity.len(), self.m, "ISA-L encode: parity shard count");
        self.pointers
            .encode_data(&self.tables, self.k, sources.iter().copied(), parity);
    }
}

/// Intel ISA-L recovery of erased data shards with prepared decode tables:
/// the surviving-row submatrix is inverted and expanded once per erasure
/// pattern, so each recovery is a single `ec_encode_data` call.
pub struct IsalDecoder {
    k: usize,
    n: usize,
    erased: usize,
    survivors: Vec<usize>,
    tables: Vec<u8>,
    pointers: IsalPointers,
}

impl IsalDecoder {
    /// Prepare recovery of the strictly increasing data-shard indices
    /// `erased` from the first `k` surviving shards of `encoder`'s code.
    #[must_use]
    pub fn new(encoder: &IsalEncoder, erased: &[usize]) -> Self {
        let (k, n) = (encoder.k, encoder.k + encoder.m);
        assert!(
            !erased.is_empty() && erased.len() <= encoder.m,
            "ISA-L recovery: erasure count {} outside 1..={}",
            erased.len(),
            encoder.m
        );
        assert!(
            erased.windows(2).all(|pair| pair[0] < pair[1]) && erased.iter().all(|&e| e < k),
            "ISA-L recovery: erased indices must be strictly increasing data-shard indices"
        );
        let survivors: Vec<usize> = (0..n)
            .filter(|index| erased.binary_search(index).is_err())
            .take(k)
            .collect();
        let submatrix: Vec<u8> = survivors
            .iter()
            .flat_map(|&row| &encoder.matrix[row * k..(row + 1) * k])
            .copied()
            .collect();
        let inverse = isal_invert(submatrix, k).expect("ISA-L Cauchy submatrix is singular");
        let coefficients: Vec<u8> = erased
            .iter()
            .flat_map(|&row| &inverse[row * k..(row + 1) * k])
            .copied()
            .collect();
        Self {
            k,
            n,
            erased: erased.len(),
            survivors,
            tables: isal_tables(k, erased.len(), &coefficients),
            pointers: IsalPointers::with_capacity(k, erased.len()),
        }
    }

    /// Rebuild the erased shards from the `n` received shards (erased entries
    /// are ignored) into `missing`, one output per erased index.
    pub fn recover(&mut self, received: &[&[u8]], missing: &mut [&mut [u8]]) {
        assert_eq!(
            received.len(),
            self.n,
            "ISA-L recovery: received shard count"
        );
        assert_eq!(
            missing.len(),
            self.erased,
            "ISA-L recovery: missing shard count"
        );
        self.pointers.encode_data(
            &self.tables,
            self.k,
            self.survivors.iter().map(|&index| received[index]),
            missing,
        );
    }
}

/// Codec selected inside klauspost/reedsolomon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KlauspostCodec {
    /// The library's default GF(2^8) matrix codec (up to 256 shards).
    Gf256,
    /// Leopard GF(2^16) (`WithLeopardGF16(true)`); shard lengths must be a
    /// multiple of 64 bytes.
    LeopardGf16,
}

/// A klauspost/reedsolomon encoder held by the Go adapter, configured with
/// one goroutine so it runs single-threaded like the other arms.
///
/// Each operation runs `iterations` library calls inside Go over the caller's
/// shards in one foreign call; shards are bound for that call only.
pub struct Klauspost {
    handle: usize,
    shard_count: usize,
    parity: usize,
    pointers: Vec<*mut u8>,
}

impl Klauspost {
    /// Create an encoder for `data` data and `parity` parity shards.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn new(data: usize, parity: usize, codec: KlauspostCodec) -> Self {
        let (c_data, c_parity) = (
            to_c_int(data, "klauspost data shards"),
            to_c_int(parity, "klauspost parity shards"),
        );
        let leopard16 = c_int::from(codec == KlauspostCodec::LeopardGf16);
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: the call takes only integers and returns an integer handle.
        // THUS: no memory is shared across the boundary.
        let handle = unsafe { grs_klauspost_new(c_data, c_parity, leopard16) };
        assert_ne!(
            handle, 0,
            "klauspost/reedsolomon rejected {data} data + {parity} parity shards ({codec:?})"
        );
        Self {
            handle,
            shard_count: data + parity,
            parity,
            pointers: Vec::with_capacity(data + parity),
        }
    }

    /// Fill the pointer table from `shards` and return the common length.
    fn bind(&mut self, shards: &mut [&mut [u8]]) -> usize {
        assert_eq!(shards.len(), self.shard_count, "klauspost: shard count");
        let len = shards[0].len();
        self.pointers.clear();
        for shard in shards.iter_mut() {
            assert_eq!(shard.len(), len, "klauspost: shard length");
            self.pointers.push(shard.as_mut_ptr());
        }
        len
    }

    /// Run `Encode` `iterations` times, writing the parity shards (the last
    /// `parity` entries of `shards`) from the data shards.
    #[allow(unsafe_code)]
    pub fn encode(&mut self, shards: &mut [&mut [u8]], iterations: u64) {
        let len = self.bind(shards);
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `bind` filled `self.pointers` with exactly `shard_count`
        //        pointers, each from a live `&mut [u8]` of exactly `len`
        //        bytes, and the adapter views each as a Go slice of `len`
        //        bytes; `self.handle` is the live handle from `new`, freed
        //        only in `Drop`.
        // THUS: every read and write the library performs stays inside the
        //       caller's shard buffers, which outlive the call.
        //
        // ALIASING
        // SINCE: the pointers come from the distinct `&mut [u8]` elements of
        //        `shards`, held exclusively for this call, and `go/main.go`
        //        clears its shard binding before returning.
        // THUS: Go's writes alias no other live borrow, and no pointer is
        //       retained past the call.
        let status = unsafe {
            grs_klauspost_encode(self.handle, self.pointers.as_mut_ptr(), len, iterations)
        };
        assert_eq!(status, 0, "klauspost/reedsolomon Encode failed");
    }

    /// Whether the parity shards match the data shards (`Verify`).
    #[allow(unsafe_code)]
    pub fn verify(&mut self, shards: &mut [&mut [u8]]) -> bool {
        let len = self.bind(shards);
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: as in `encode`: `shard_count` pointers to live `len`-byte
        //        shards and the live handle from `new`.
        // THUS: every read stays inside the caller's shard buffers.
        //
        // ALIASING
        // SINCE: as in `encode`: distinct exclusive shard borrows, binding
        //        cleared before the adapter returns.
        // THUS: no access aliases another live borrow or outlives the call.
        let status = unsafe { grs_klauspost_verify(self.handle, self.pointers.as_mut_ptr(), len) };
        assert!(status >= 0, "klauspost/reedsolomon Verify failed");
        status == 1
    }

    /// Run `ReconstructData` `iterations` times with the first `erased`
    /// (data) shards marked missing; they are rebuilt in place.
    #[allow(unsafe_code)]
    pub fn reconstruct_data(&mut self, shards: &mut [&mut [u8]], erased: usize, iterations: u64) {
        assert!(
            erased <= self.parity && erased <= self.shard_count - self.parity,
            "klauspost: {erased} erased data shards exceed the parity or data count"
        );
        let len = self.bind(shards);
        let c_erased = to_c_int(erased, "klauspost erased shards");
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: as in `encode`: `shard_count` pointers to live `len`-byte
        //        shards and the live handle from `new`; the missing shards
        //        are passed with length 0 and capacity `len`, so the library
        //        reslices them within that capacity, and the adapter checks
        //        each rebuilt shard still starts at the caller's pointer.
        // THUS: every read and write stays inside the caller's buffers.
        //
        // ALIASING
        // SINCE: as in `encode`: distinct exclusive shard borrows, binding
        //        cleared before the adapter returns.
        // THUS: no access aliases another live borrow or outlives the call.
        let status = unsafe {
            grs_klauspost_reconstruct_data(
                self.handle,
                self.pointers.as_mut_ptr(),
                len,
                c_erased,
                iterations,
            )
        };
        assert_ne!(
            status, -2,
            "klauspost/reedsolomon rebuilt a shard outside the caller's buffer"
        );
        assert_eq!(status, 0, "klauspost/reedsolomon ReconstructData failed");
    }
}

impl Drop for Klauspost {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `self.handle` came from `grs_klauspost_new`, `Klauspost` is
        //        neither `Clone` nor `Copy`, and `drop` runs once.
        // THUS: the Go handle is released exactly once and never used after.
        unsafe { grs_klauspost_free(self.handle) };
    }
}

/// Instruction-set extensions klauspost/reedsolomon detected at startup,
/// in the library's own option-report vocabulary.
#[must_use]
#[allow(unsafe_code)]
pub fn klauspost_cpu_options() -> String {
    let mut buffer = [0u8; 128];
    // SAFETY:
    // MEMORY VALIDITY
    // SINCE: the adapter copies at most `capacity = buffer.len()` bytes into
    //        a Go slice of that length over `buffer`.
    // THUS: every write stays inside the live local array.
    //
    // ALIASING
    // SINCE: `buffer` is a local array with no outstanding borrow.
    // THUS: the writes alias nothing.
    let written = unsafe { grs_klauspost_cpu_options(buffer.as_mut_ptr(), buffer.len()) };
    assert!(written <= buffer.len(), "klauspost CPU report overflow");
    String::from_utf8_lossy(&buffer[..written]).into_owned()
}
