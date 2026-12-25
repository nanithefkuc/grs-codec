//! Independent-column shard operations. Inputs are immutable; emitted lanes are
//! canonical even when an input uses a noncanonical alias encoding.
use crate::{
    additive::{self, AdditiveEncoder, AdditiveParity, AdditiveRecovery, RecoveryFactory},
    algebra,
    code::{GrsCode, ProjectivePoint},
    decode::DecodeReport,
    encode::{self, PreparedParityMap, Workspace},
    error::Error,
    recover::RecoveryPlan,
};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use fgf::{Elem, FieldBuffer, FieldElem, binary::BinaryField, ops};
use linear_code::{
    code::{Code, Encoder},
    decode::UniqueDecoder,
};
use poly_ring::eval::EvaluationDomain;

/// Status of one scalar codeword column after shard decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnStatus {
    /// No result was committed, including columns after a global resource error.
    NotProcessed,
    /// Bounded-distance correction completed.
    Decoded(DecodeReport),
    /// Valid-shaped data could not be recovered; output column is unchanged.
    Failed(Error),
}

/// Summary of one shard-recovery call.
///
/// Recovery succeeds or fails per column only when the plan checks surplus
/// observations; the indices of rejected columns are available from
/// [`BatchWorkspace::recovery_failed_columns`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardRecoveryReport {
    /// Erased coordinates reconstructed in every recovered column.
    pub filled: usize,
    /// Columns whose surplus observations disagreed with the recovered
    /// codeword; their output bytes are unchanged. Always zero for plans
    /// without surplus checking.
    pub failed_columns: usize,
}

const L1_SMALL_TILE_BYTES: usize = 4 * 1024;
const L1_MEDIUM_TILE_BYTES: usize = 16 * 1024;
const L1_SHARD_TILE_BYTES: usize = 32 * 1024;
/// Maximum source slices staged per stack window when driving `fgf` matrix
/// and gather kernels, keeping wide (`k > 64`) shard recovery allocation-free
/// without storing borrowed slice references in `BatchWorkspace`.
const SOURCE_STACK_CAP: usize = 256;

// --- GRS-agnostic shard-matrix mechanics (isolated for future linear-code lift) ---

struct ChunkedMatrix<F: FieldBuffer> {
    chunks: Vec<ops::CoeffMatrix<F>>,
}

impl<F: FieldBuffer> ChunkedMatrix<F> {
    fn from_source_major(coefficients: &[Elem<F>], k: usize, output_rows: &[usize]) -> Self {
        let p = output_rows.len();
        if p == 0 {
            return Self { chunks: Vec::new() };
        }
        let mut chunks = Vec::with_capacity(k.div_ceil(SOURCE_STACK_CAP));
        let mut src_start = 0;
        while src_start < k {
            let chunk_k = (k - src_start).min(SOURCE_STACK_CAP);
            let mut source_major = alloc::vec![Elem::<F>::ZERO; chunk_k * p];
            for (out_idx, &row) in output_rows.iter().enumerate() {
                for local in 0..chunk_k {
                    source_major[local * p + out_idx] = coefficients[row * k + src_start + local];
                }
            }
            chunks.push(ops::CoeffMatrix::from_source_major(
                chunk_k,
                p,
                &source_major,
            ));
            src_start += chunk_k;
        }
        Self { chunks }
    }
}

fn find_identity_source<F: FieldBuffer>(row: &[Elem<F>]) -> Option<usize> {
    let mut found = None;
    for (idx, &coeff) in row.iter().enumerate() {
        if coeff.is_zero() {
            continue;
        }
        if coeff.is_one() && found.is_none() {
            found = Some(idx);
        } else {
            return None;
        }
    }
    found
}

fn build_source_major<F: FieldBuffer>(
    coefficients: &[Elem<F>],
    k: usize,
    output_rows: &[usize],
) -> ops::CoeffMatrix<F> {
    let p = output_rows.len();
    let mut source_major = alloc::vec![Elem::<F>::ZERO; k * p];
    for (out_idx, &row) in output_rows.iter().enumerate() {
        for src in 0..k {
            source_major[src * p + out_idx] = coefficients[row * k + src];
        }
    }
    ops::CoeffMatrix::from_source_major(k, p, &source_major)
}

fn contiguous_start(indices: &[usize]) -> Option<usize> {
    let &first = indices.first()?;
    indices
        .iter()
        .enumerate()
        .all(|(i, &v)| v == first + i)
        .then_some(first)
}

fn eval_dense_tiled_matrix<F: FieldBuffer>(
    matrix: &ops::CoeffMatrix<F>,
    fallback_vecs: &[ops::CoeffVec<F>],
    output_rows: &[usize],
    sources: &[&[u8]],
    outputs: &mut [&mut [u8]],
    bytes: usize,
) {
    let p = output_rows.len();
    if p == 0 || bytes == 0 {
        return;
    }
    if let Some(start) = contiguous_start(output_rows) {
        let dsts = &mut outputs[start..start + p];
        ops::mul_into_matrix_rows_with::<F>(dsts, matrix, sources);
        for dst in dsts.iter_mut() {
            ops::canonicalize_assign::<F>(dst);
        }
        return;
    }
    if p <= 64 && output_rows.windows(2).all(|w| w[0] < w[1]) {
        let mut dsts: [&mut [u8]; 64] = core::array::from_fn(|_| &mut [][..]);
        let mut out_idx = 0;
        for (row, slice) in outputs.iter_mut().enumerate() {
            if out_idx < p && output_rows[out_idx] == row {
                dsts[out_idx] = slice;
                out_idx += 1;
            }
        }
        debug_assert_eq!(out_idx, p);
        ops::mul_into_matrix_rows_with::<F>(&mut dsts[..p], matrix, sources);
        for dst in &mut dsts[..p] {
            ops::canonicalize_assign::<F>(dst);
        }
        return;
    }
    with_stack_tile(p.saturating_mul(bytes), |tile| {
        let max_chunk = (tile.len() / p) / F::BYTES * F::BYTES;
        if max_chunk < F::BYTES {
            for (&row, vec) in output_rows.iter().zip(fallback_vecs) {
                ops::mul_into_gather_with::<F>(outputs[row], vec.as_ref(), sources);
                ops::canonicalize_assign::<F>(outputs[row]);
            }
            return;
        }
        let mut src_buf = [&[][..]; SOURCE_STACK_CAP];
        let mut offset = 0;
        while offset < bytes {
            let chunk = (bytes - offset).min(max_chunk);
            let tile_used = p * chunk;
            let dst_tile = &mut tile[..tile_used];
            let k = sources.len();
            if k <= SOURCE_STACK_CAP {
                for (slot, &src) in src_buf[..k].iter_mut().zip(sources) {
                    *slot = &src[offset..offset + chunk];
                }
                ops::mul_into_matrix_with::<F>(dst_tile, chunk, matrix, &src_buf[..k]);
            } else {
                let chunk_srcs: Vec<&[u8]> = sources
                    .iter()
                    .map(|&src| &src[offset..offset + chunk])
                    .collect();
                ops::mul_into_matrix_with::<F>(dst_tile, chunk, matrix, &chunk_srcs);
            }
            ops::canonicalize_assign::<F>(dst_tile);
            for (out_idx, &row) in output_rows.iter().enumerate() {
                let src_start = out_idx * chunk;
                outputs[row][offset..offset + chunk]
                    .copy_from_slice(&dst_tile[src_start..src_start + chunk]);
            }
            offset += chunk;
        }
    });
}

fn eval_contiguous_matrix<F: FieldBuffer>(
    dst: &mut [u8],
    bytes: usize,
    matrix: &ops::CoeffMatrix<F>,
    sources: &[&[u8]],
) {
    ops::mul_into_matrix_with::<F>(dst, bytes, matrix, sources);
}

/// Stage a slice of source references on the stack using the smallest window
/// that fits `count` (`32`, `64`, or `SOURCE_STACK_CAP`) to avoid zeroing
/// 4 KiB on narrow codes while keeping wide (`k > 64`) operations
/// allocation-free.
fn with_source_window<'a, R>(count: usize, f: impl FnOnce(&mut [&'a [u8]]) -> R) -> R {
    if count <= 32 {
        let mut buf = [&[][..]; 32];
        f(&mut buf[..count])
    } else if count <= 64 {
        let mut buf = [&[][..]; 64];
        f(&mut buf[..count])
    } else {
        let mut buf = [&[][..]; SOURCE_STACK_CAP];
        f(&mut buf[..count])
    }
}

fn eval_selected_contiguous_matrix<F: FieldBuffer>(
    dst: &mut [u8],
    bytes: usize,
    matrix: &ChunkedMatrix<F>,
    received: &[&[u8]],
    indices: &[usize],
    contiguous_info: Option<usize>,
) {
    if let (Some(start), [chunk_mat]) = (contiguous_info, matrix.chunks.as_slice()) {
        ops::mul_into_matrix_with::<F>(
            dst,
            bytes,
            chunk_mat,
            &received[start..start + indices.len()],
        );
        return;
    }
    let first_k = matrix
        .chunks
        .first()
        .map_or(0, ops::CoeffMatrix::source_count);
    let max_k = if matrix.chunks.len() <= 1 {
        first_k
    } else {
        SOURCE_STACK_CAP
    };
    with_source_window(max_k, |src_buf| {
        let mut src_start = 0;
        for (chunk_idx, chunk_mat) in matrix.chunks.iter().enumerate() {
            let chunk_k = chunk_mat.source_count();
            let window = &mut src_buf[..chunk_k];
            for (slot, &coord) in window
                .iter_mut()
                .zip(&indices[src_start..src_start + chunk_k])
            {
                *slot = received[coord];
            }
            if chunk_idx == 0 {
                ops::mul_into_matrix_with::<F>(dst, bytes, chunk_mat, window);
            } else {
                ops::mul_add_matrix_with::<F>(dst, bytes, chunk_mat, window);
            }
            src_start += chunk_k;
        }
    });
}

fn eval_gather_row<F: FieldBuffer>(
    dst: &mut [u8],
    coeffs: &[Elem<F>],
    received: &[&[u8]],
    indices: &[usize],
) {
    let max_k = coeffs.len().min(SOURCE_STACK_CAP);
    with_source_window(max_k, |src_buf| {
        let mut offset = 0;
        let mut chunk_idx = 0usize;
        while offset < coeffs.len() {
            let chunk_k = (coeffs.len() - offset).min(SOURCE_STACK_CAP);
            let window = &mut src_buf[..chunk_k];
            for (slot, &coord) in window.iter_mut().zip(&indices[offset..offset + chunk_k]) {
                *slot = received[coord];
            }
            let coeff_slice = &coeffs[offset..offset + chunk_k];
            if chunk_idx == 0 {
                ops::mul_into_gather::<F>(dst, coeff_slice, window);
            } else {
                ops::mul_add_gather::<F>(dst, coeff_slice, window);
            }
            offset += chunk_k;
            chunk_idx += 1;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn eval_tiled_matrix<F: FieldBuffer>(
    matrix: &ChunkedMatrix<F>,
    fallback_rows: &[Vec<Elem<F>>],
    output_rows: &[usize],
    received: &[&[u8]],
    indices: &[usize],
    contiguous_info: Option<usize>,
    outputs: &mut [&mut [u8]],
    bytes: usize,
    tile: &mut [u8],
) {
    let p = output_rows.len();
    if p == 0 || bytes == 0 {
        return;
    }
    if let (Some(out_start), Some(info_start), [chunk_mat]) = (
        contiguous_start(output_rows),
        contiguous_info,
        matrix.chunks.as_slice(),
    ) {
        let dsts = &mut outputs[out_start..out_start + p];
        ops::mul_into_matrix_rows_with::<F>(
            dsts,
            chunk_mat,
            &received[info_start..info_start + indices.len()],
        );
        for dst in dsts.iter_mut() {
            ops::canonicalize_assign::<F>(dst);
        }
        return;
    }
    let max_k = if matrix.chunks.len() <= 1 {
        matrix
            .chunks
            .first()
            .map_or(0, ops::CoeffMatrix::source_count)
    } else {
        SOURCE_STACK_CAP
    };
    if p <= 64 && output_rows.windows(2).all(|w| w[0] < w[1]) {
        let mut dsts: [&mut [u8]; 64] = core::array::from_fn(|_| &mut [][..]);
        let mut out_idx = 0;
        for (row, slice) in outputs.iter_mut().enumerate() {
            if out_idx < p && output_rows[out_idx] == row {
                dsts[out_idx] = slice;
                out_idx += 1;
            }
        }
        debug_assert_eq!(out_idx, p);
        with_source_window(max_k, |src_buf| {
            let mut src_start = 0;
            for (chunk_idx, chunk_mat) in matrix.chunks.iter().enumerate() {
                let chunk_k = chunk_mat.source_count();
                let window = &mut src_buf[..chunk_k];
                for (slot, &coord) in window
                    .iter_mut()
                    .zip(&indices[src_start..src_start + chunk_k])
                {
                    *slot = received[coord];
                }
                if chunk_idx == 0 {
                    ops::mul_into_matrix_rows_with::<F>(&mut dsts[..p], chunk_mat, window);
                } else {
                    ops::mul_add_matrix_rows_with::<F>(&mut dsts[..p], chunk_mat, window);
                }
                src_start += chunk_k;
            }
        });
        for dst in &mut dsts[..p] {
            ops::canonicalize_assign::<F>(dst);
        }
        return;
    }
    let max_chunk = (tile.len() / p) / F::BYTES * F::BYTES;
    if max_chunk < F::BYTES {
        for (&row, coeffs) in output_rows.iter().zip(fallback_rows) {
            eval_gather_row::<F>(outputs[row], coeffs, received, indices);
            ops::canonicalize_assign::<F>(outputs[row]);
        }
        return;
    }
    with_source_window(max_k, |src_buf| {
        let mut offset = 0;
        while offset < bytes {
            let chunk = (bytes - offset).min(max_chunk);
            let tile_used = p * chunk;
            let dst_tile = &mut tile[..tile_used];
            let mut src_start = 0;
            for (chunk_idx, chunk_mat) in matrix.chunks.iter().enumerate() {
                let chunk_k = chunk_mat.source_count();
                let window = &mut src_buf[..chunk_k];
                for (slot, &coord) in window
                    .iter_mut()
                    .zip(&indices[src_start..src_start + chunk_k])
                {
                    *slot = &received[coord][offset..offset + chunk];
                }
                if chunk_idx == 0 {
                    ops::mul_into_matrix_with::<F>(dst_tile, chunk, chunk_mat, window);
                } else {
                    ops::mul_add_matrix_with::<F>(dst_tile, chunk, chunk_mat, window);
                }
                src_start += chunk_k;
            }
            ops::canonicalize_assign::<F>(dst_tile);
            for (out_idx, &row) in output_rows.iter().enumerate() {
                let src_start = out_idx * chunk;
                outputs[row][offset..offset + chunk]
                    .copy_from_slice(&dst_tile[src_start..src_start + chunk]);
            }
            offset += chunk;
        }
    });
}

fn eval_tiled_matrix_direct<F: FieldBuffer>(
    matrix: &ops::CoeffMatrix<F>,
    sources: &[&[u8]],
    outputs: &mut [&mut [u8]],
    bytes: usize,
) {
    if outputs.is_empty() || bytes == 0 {
        return;
    }
    ops::mul_into_matrix_rows_with::<F>(outputs, matrix, sources);
    for dst in outputs.iter_mut() {
        ops::canonicalize_assign::<F>(dst);
    }
}

/// Copy `src` into `dst`, restricted to the lanes whose `mask` flag is set.
fn write_masked<F: FieldBuffer>(dst: &mut [u8], src: &[u8], mask: Option<&[bool]>) {
    match mask {
        None => dst.copy_from_slice(src),
        Some(mask) => {
            let lanes = dst
                .chunks_exact_mut(F::BYTES)
                .zip(src.chunks_exact(F::BYTES));
            for ((lane, source), &ok) in lanes.zip(mask) {
                if ok {
                    lane.copy_from_slice(source);
                }
            }
        }
    }
}

pub(crate) fn with_stack_tile<R>(needed: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    if needed <= L1_SMALL_TILE_BYTES {
        let mut tile = [0u8; L1_SMALL_TILE_BYTES];
        f(&mut tile)
    } else if needed <= L1_MEDIUM_TILE_BYTES {
        let mut tile = [0u8; L1_MEDIUM_TILE_BYTES];
        f(&mut tile)
    } else {
        let mut tile = [0u8; L1_SHARD_TILE_BYTES];
        f(&mut tile)
    }
}

#[allow(clippy::too_many_arguments)]
fn check_rows_against_received<F: FieldBuffer>(
    matrix: &ChunkedMatrix<F>,
    fallback_rows: &[Vec<Elem<F>>],
    check_rows: &[usize],
    info_indices: &[usize],
    received: &[&[u8]],
    bytes: usize,
    columns: usize,
    tile: &mut [u8],
    row_buf: &mut Vec<u8>,
    col_ok: &mut Vec<bool>,
) -> bool {
    let p = check_rows.len();
    if p == 0 || bytes == 0 {
        col_ok.clear();
        return true;
    }
    col_ok.clear();
    col_ok.resize(columns, true);
    let mut all_ok = true;
    let max_chunk = (tile.len() / p) / F::BYTES * F::BYTES;
    if max_chunk < F::BYTES {
        row_buf.resize(bytes, 0);
        for (&row, coeffs) in check_rows.iter().zip(fallback_rows) {
            eval_gather_row::<F>(row_buf, coeffs, received, info_indices);
            ops::canonicalize_assign::<F>(row_buf);
            if !ops::is_equal::<F>(row_buf, received[row]) {
                all_ok = false;
                for (col, ok) in col_ok.iter_mut().enumerate() {
                    if *ok {
                        let start = col * F::BYTES;
                        let expected = F::decode(&row_buf[start..start + F::BYTES]);
                        let observed = F::decode(&received[row][start..start + F::BYTES]);
                        if expected != observed {
                            *ok = false;
                        }
                    }
                }
            }
        }
        return all_ok;
    }
    let max_k = if matrix.chunks.len() <= 1 {
        matrix
            .chunks
            .first()
            .map_or(0, ops::CoeffMatrix::source_count)
    } else {
        SOURCE_STACK_CAP
    };
    with_source_window(max_k, |src_buf| {
        let mut offset = 0;
        while offset < bytes {
            let chunk = (bytes - offset).min(max_chunk);
            let tile_used = p * chunk;
            let dst_tile = &mut tile[..tile_used];
            let mut src_start = 0;
            for (chunk_idx, chunk_mat) in matrix.chunks.iter().enumerate() {
                let chunk_k = chunk_mat.source_count();
                let window = &mut src_buf[..chunk_k];
                for (slot, &coord) in window
                    .iter_mut()
                    .zip(&info_indices[src_start..src_start + chunk_k])
                {
                    *slot = &received[coord][offset..offset + chunk];
                }
                if chunk_idx == 0 {
                    ops::mul_into_matrix_with::<F>(dst_tile, chunk, chunk_mat, window);
                } else {
                    ops::mul_add_matrix_with::<F>(dst_tile, chunk, chunk_mat, window);
                }
                src_start += chunk_k;
            }
            ops::canonicalize_assign::<F>(dst_tile);
            let col_base = offset / F::BYTES;
            let chunk_cols = chunk / F::BYTES;
            for (out_idx, &row) in check_rows.iter().enumerate() {
                let start = out_idx * chunk;
                let expected_slice = &dst_tile[start..start + chunk];
                let observed_slice = &received[row][offset..offset + chunk];
                if !ops::is_equal::<F>(expected_slice, observed_slice) {
                    all_ok = false;
                    for local_col in 0..chunk_cols {
                        let col = col_base + local_col;
                        if col_ok[col] {
                            let c_off = local_col * F::BYTES;
                            let exp = F::decode(&expected_slice[c_off..c_off + F::BYTES]);
                            let obs = F::decode(&observed_slice[c_off..c_off + F::BYTES]);
                            if exp != obs {
                                col_ok[col] = false;
                            }
                        }
                    }
                }
            }
            offset += chunk;
        }
    });
    all_ok
}

// --- Cached recovery and clean-column screening state ---

fn sorted_positions(haystack: &[usize], needles: &[usize]) -> Vec<usize> {
    let mut positions = Vec::with_capacity(needles.len());
    let mut scan = 0;
    for &needle in needles {
        while haystack[scan] != needle {
            scan += 1;
        }
        positions.push(scan);
        scan += 1;
    }
    positions
}

type PreparedRows<F> = (ChunkedMatrix<F>, Vec<Vec<Elem<F>>>);

fn unpack_parity_subset<F: FieldBuffer>(
    map: &PreparedParityMap,
    k: usize,
    parity_positions: &[usize],
) -> Result<PreparedRows<F>, Error> {
    let p = parity_positions.len();
    if p == 0 {
        return Ok((ChunkedMatrix { chunks: Vec::new() }, Vec::new()));
    }
    let mut vecs = algebra::reserved(p, "GRS shard parity rows")?;
    let mut row_tmp = algebra::reserved(k, "GRS shard parity row")?;
    row_tmp.resize(k, Elem::<F>::ZERO);
    for &pos in parity_positions {
        map.decode_row_into::<F>(pos, &mut row_tmp);
        vecs.push(row_tmp.clone());
    }
    let mut chunks = Vec::with_capacity(k.div_ceil(SOURCE_STACK_CAP));
    let mut src_start = 0;
    while src_start < k {
        let chunk_k = (k - src_start).min(SOURCE_STACK_CAP);
        let mut chunk = algebra::reserved(chunk_k * p, "GRS shard parity chunk")?;
        chunk.resize(chunk_k * p, Elem::<F>::ZERO);
        for (out_idx, row) in vecs.iter().enumerate() {
            for local in 0..chunk_k {
                chunk[local * p + out_idx] = row[src_start + local];
            }
        }
        chunks.push(ops::CoeffMatrix::from_source_major(chunk_k, p, &chunk));
        src_start += chunk_k;
    }
    Ok((ChunkedMatrix { chunks }, vecs))
}

fn source_major_all<F: FieldBuffer>(
    source_major: &[Elem<F>],
    k: usize,
    p: usize,
) -> Result<PreparedRows<F>, Error> {
    if p == 0 {
        return Ok((ChunkedMatrix { chunks: Vec::new() }, Vec::new()));
    }
    let mut chunks = Vec::with_capacity(k.div_ceil(SOURCE_STACK_CAP));
    let mut src_start = 0;
    while src_start < k {
        let chunk_k = (k - src_start).min(SOURCE_STACK_CAP);
        let start = src_start * p;
        let end = (src_start + chunk_k) * p;
        chunks.push(ops::CoeffMatrix::from_source_major(
            chunk_k,
            p,
            &source_major[start..end],
        ));
        src_start += chunk_k;
    }
    let mut vecs = algebra::reserved(p, "GRS shard parity rows")?;
    for out_idx in 0..p {
        let mut row = algebra::reserved(k, "GRS shard parity row")?;
        for src in 0..k {
            row.push(source_major[src * p + out_idx]);
        }
        vecs.push(row);
    }
    Ok((ChunkedMatrix { chunks }, vecs))
}

fn source_major_subset<F: FieldBuffer>(
    source_major: &[Elem<F>],
    k: usize,
    total_p: usize,
    subset_cols: &[usize],
) -> Result<PreparedRows<F>, Error> {
    let p = subset_cols.len();
    if p == 0 {
        return Ok((ChunkedMatrix { chunks: Vec::new() }, Vec::new()));
    }
    let mut chunks = Vec::with_capacity(k.div_ceil(SOURCE_STACK_CAP));
    let mut src_start = 0;
    while src_start < k {
        let chunk_k = (k - src_start).min(SOURCE_STACK_CAP);
        let mut chunk = algebra::reserved(chunk_k * p, "GRS shard parity chunk")?;
        chunk.resize(chunk_k * p, Elem::<F>::ZERO);
        for local in 0..chunk_k {
            let src_row = &source_major[(src_start + local) * total_p..];
            let dst_row = &mut chunk[local * p..(local + 1) * p];
            for (dst, &col) in dst_row.iter_mut().zip(subset_cols) {
                *dst = src_row[col];
            }
        }
        chunks.push(ops::CoeffMatrix::from_source_major(chunk_k, p, &chunk));
        src_start += chunk_k;
    }
    let mut vecs = algebra::reserved(p, "GRS shard parity rows")?;
    for &col in subset_cols {
        let mut row = algebra::reserved(k, "GRS shard parity row")?;
        for src in 0..k {
            row.push(source_major[src * total_p + col]);
        }
        vecs.push(row);
    }
    Ok((ChunkedMatrix { chunks }, vecs))
}

enum RecoveryBackend<F: FieldBuffer> {
    Additive(Box<dyn AdditiveRecovery<F>>),
    Dense {
        is_info: Vec<bool>,
        contiguous_info: Option<usize>,
        missing_matrix: ChunkedMatrix<F>,
        missing_vecs: Vec<Vec<Elem<F>>>,
        surplus_rows: Vec<usize>,
        surplus_matrix: ChunkedMatrix<F>,
        surplus_vecs: Vec<Vec<Elem<F>>>,
    },
}

struct CachedRecovery<F: FieldBuffer> {
    code_identity: Arc<()>,
    info_set: Vec<usize>,
    erased: Vec<bool>,
    missing_rows: Vec<usize>,
    has_surplus: bool,
    backend: RecoveryBackend<F>,
}

struct CachedCleanScreen<F: FieldBuffer> {
    code_identity: Arc<()>,
    info_indices: Vec<usize>,
    parity_rows: Vec<usize>,
    parity_matrix: ChunkedMatrix<F>,
    parity_vecs: Vec<Vec<Elem<F>>>,
}

/// Scalar staging, cached shard-recovery coefficients, and reusable polynomial
/// scratch for shard decoding and recovery.
pub struct BatchWorkspace<F: FieldBuffer> {
    scalar: Workspace<F>,
    input: Vec<Elem<F>>,
    output: Vec<Elem<F>>,
    recovery: Option<CachedRecovery<F>>,
    clean_screen: Option<CachedCleanScreen<F>>,
    additive_recovery: Option<RecoveryFactory<F>>,
    additive_scratch: Vec<u8>,
    tile_buf: Vec<u8>,
    row_buf: Vec<u8>,
    col_ok: Vec<bool>,
}
impl<F: FieldBuffer> core::fmt::Debug for BatchWorkspace<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BatchWorkspace")
            .field("length", &self.scalar.n)
            .field("dimension", &self.scalar.k)
            .field("recovery_cached", &self.recovery.is_some())
            .field("additive_recovery", &self.additive_recovery.is_some())
            .finish()
    }
}
impl<F: BinaryField + FieldBuffer> BatchWorkspace<F> {
    /// As [`BatchWorkspace::new`], additionally allowing shard recovery to run
    /// through an additive-FFT erasure schedule when the code has the
    /// bit-prefix support of [`GrsCode::indexed`] without infinity and the
    /// schedule's estimated cost is clearly below the dense recovery matrix.
    /// Recovered bytes and surplus verdicts are identical either way;
    /// [`BatchWorkspace::uses_additive_recovery`] reports the route bound by
    /// the most recent recovery call.
    pub fn new_binary(code: &GrsCode<F>) -> Result<Self, Error> {
        let mut workspace = Self::new(code)?;
        workspace.additive_recovery = Some(additive::plan_recovery::<F>);
        Ok(workspace)
    }
}
impl<F: FieldBuffer> BatchWorkspace<F> {
    /// Reserve geometry-compatible input/output staging.
    pub fn new(code: &GrsCode<F>) -> Result<Self, Error> {
        let mut input = algebra::reserved(code.length(), "GRS batch input")?;
        input.resize(code.length(), Elem::<F>::ZERO);
        let mut output = algebra::reserved(code.length(), "GRS batch output")?;
        output.resize(code.length(), Elem::<F>::ZERO);
        Ok(Self {
            scalar: Workspace::new(code)?,
            input,
            output,
            recovery: None,
            clean_screen: None,
            additive_recovery: None,
            additive_scratch: Vec::new(),
            tile_buf: alloc::vec![0u8; L1_SHARD_TILE_BYTES],
            row_buf: Vec::new(),
            col_ok: Vec::new(),
        })
    }
    /// Whether the recovery plan bound by the most recent shard recovery call
    /// runs through an additive-FFT schedule rather than the dense matrix.
    pub fn uses_additive_recovery(&self) -> bool {
        self.recovery
            .as_ref()
            .is_some_and(|cached| matches!(cached.backend, RecoveryBackend::Additive(_)))
    }
    /// Columns rejected by the surplus check of the most recent shard
    /// recovery call on this workspace, in ascending order. Empty when that
    /// call reported no failed columns; invalidated by the next shard decode
    /// or recovery call.
    pub fn recovery_failed_columns(&self) -> impl Iterator<Item = usize> + '_ {
        self.col_ok
            .iter()
            .enumerate()
            .filter_map(|(column, &ok)| (!ok).then_some(column))
    }
    fn bind_recovery(&mut self, plan: &RecoveryPlan<'_, F>) -> Result<(), Error> {
        let code = plan.code();
        if self.recovery.as_ref().is_some_and(|c| {
            Arc::ptr_eq(&c.code_identity, &code.identity)
                && c.info_set == plan.information_set()
                && c.erased == plan.erased
                && (!plan.check_surplus || c.has_surplus)
        }) {
            return Ok(());
        }
        let n = code.length();
        let k = code.k;
        let missing_rows: Vec<usize> = (0..n).filter(|&r| plan.erased[r]).collect();
        if let Some(schedule) = self
            .additive_recovery
            .and_then(|factory| factory(code, &plan.erased))
        {
            self.recovery = Some(CachedRecovery {
                code_identity: Arc::clone(&code.identity),
                info_set: plan.information_set().to_vec(),
                erased: plan.erased.clone(),
                missing_rows,
                has_surplus: true,
                backend: RecoveryBackend::Additive(schedule),
            });
            return Ok(());
        }
        let mut is_info = alloc::vec![false; n];
        for &coord in plan.information_set() {
            is_info[coord] = true;
        }
        let contiguous_info = contiguous_start(plan.information_set());
        let surplus_rows: Vec<usize> = (0..n).filter(|&r| !plan.erased[r] && !is_info[r]).collect();
        let (missing_matrix, missing_vecs, surplus_matrix, surplus_vecs, has_surplus) =
            if let Some(map) = &plan.encoder.parity_map {
                let missing_pos = sorted_positions(&map.parity_coords, &missing_rows);
                let surplus_pos = sorted_positions(&map.parity_coords, &surplus_rows);
                let (mm, mv) = unpack_parity_subset::<F>(map, k, &missing_pos)?;
                let (sm, sv) = unpack_parity_subset::<F>(map, k, &surplus_pos)?;
                (mm, mv, sm, sv, true)
            } else if plan.check_surplus || surplus_rows.is_empty() {
                let parity_all: Vec<usize> = (0..n).filter(|&r| !is_info[r]).collect();
                if let Some(source_major) = plan.encoder.affine_source_major_for(&parity_all)? {
                    if surplus_rows.is_empty() {
                        let (mm, mv) = source_major_all::<F>(&source_major, k, parity_all.len())?;
                        (
                            mm,
                            mv,
                            ChunkedMatrix { chunks: Vec::new() },
                            Vec::new(),
                            true,
                        )
                    } else {
                        let missing_pos = sorted_positions(&parity_all, &missing_rows);
                        let surplus_pos = sorted_positions(&parity_all, &surplus_rows);
                        let (mm, mv) = source_major_subset::<F>(
                            &source_major,
                            k,
                            parity_all.len(),
                            &missing_pos,
                        )?;
                        let (sm, sv) = source_major_subset::<F>(
                            &source_major,
                            k,
                            parity_all.len(),
                            &surplus_pos,
                        )?;
                        (mm, mv, sm, sv, true)
                    }
                } else {
                    self.bind_recovery_probe(plan, n, k, &missing_rows, &surplus_rows)?
                }
            } else if let Some(source_major) =
                plan.encoder.affine_source_major_for(&missing_rows)?
            {
                let (mm, mv) = source_major_all::<F>(&source_major, k, missing_rows.len())?;
                (
                    mm,
                    mv,
                    ChunkedMatrix { chunks: Vec::new() },
                    Vec::new(),
                    false,
                )
            } else {
                self.bind_recovery_probe(plan, n, k, &missing_rows, &surplus_rows)?
            };
        self.recovery = Some(CachedRecovery {
            code_identity: Arc::clone(&code.identity),
            info_set: plan.information_set().to_vec(),
            erased: plan.erased.clone(),
            missing_rows,
            has_surplus,
            backend: RecoveryBackend::Dense {
                is_info,
                contiguous_info,
                missing_matrix,
                missing_vecs,
                surplus_rows,
                surplus_matrix,
                surplus_vecs,
            },
        });
        Ok(())
    }
    #[allow(clippy::type_complexity)]
    fn bind_recovery_probe(
        &mut self,
        plan: &RecoveryPlan<'_, F>,
        n: usize,
        k: usize,
        missing_rows: &[usize],
        surplus_rows: &[usize],
    ) -> Result<
        (
            ChunkedMatrix<F>,
            Vec<Vec<Elem<F>>>,
            ChunkedMatrix<F>,
            Vec<Vec<Elem<F>>>,
            bool,
        ),
        Error,
    > {
        let area = k
            .checked_mul(n)
            .expect("GRS shard recovery: coefficient area overflow");
        let mut coefficients = algebra::reserved(area, "GRS shard recovery coefficients")?;
        coefficients.resize(area, Elem::<F>::ZERO);
        let mut message = alloc::vec![Elem::<F>::ZERO; k];
        let mut word = alloc::vec![Elem::<F>::ZERO; n];
        for source in 0..k {
            message[source] = Elem::<F>::ONE;
            plan.encoder
                .encode_into(&message, &mut word, &mut self.scalar)?;
            for (output, &coefficient) in word.iter().enumerate() {
                coefficients[output * k + source] = coefficient;
            }
            message[source] = Elem::<F>::ZERO;
        }
        let missing_matrix = ChunkedMatrix::from_source_major(&coefficients, k, missing_rows);
        let missing_vecs = missing_rows
            .iter()
            .map(|&r| coefficients[r * k..(r + 1) * k].to_vec())
            .collect();
        let surplus_matrix = ChunkedMatrix::from_source_major(&coefficients, k, surplus_rows);
        let surplus_vecs = surplus_rows
            .iter()
            .map(|&r| coefficients[r * k..(r + 1) * k].to_vec())
            .collect();
        Ok((
            missing_matrix,
            missing_vecs,
            surplus_matrix,
            surplus_vecs,
            true,
        ))
    }
    fn bind_clean_screen(&mut self, code: &GrsCode<F>) -> Result<(), Error> {
        if self
            .clean_screen
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(&c.code_identity, &code.identity))
        {
            return Ok(());
        }
        let n = code.length();
        let k = code.k;
        let info_indices: Vec<usize> = (0..k).collect();
        let parity_rows: Vec<usize> = (k..n).collect();
        let (parity_matrix, parity_vecs) = if code.infinity().is_none() {
            let mut info_points = algebra::reserved(k, "GRS clean screen info points")?;
            let mut parity_points = algebra::reserved(n - k, "GRS clean screen parity points")?;
            for (i, point) in code.points.iter().enumerate() {
                let ProjectivePoint::Finite(x) = *point else {
                    unreachable!("checked no infinity point");
                };
                if i < k {
                    info_points.push(x);
                } else {
                    parity_points.push(x);
                }
            }
            let domain = EvaluationDomain::arbitrary(info_points.clone())?;
            let source_major = encode::affine_parity_source_major(
                code,
                &info_indices,
                &info_points,
                &domain,
                &parity_rows,
                &parity_points,
            )?;
            source_major_all::<F>(&source_major, k, n - k)?
        } else {
            let encoder = code.systematic(&info_indices)?;
            let area = k
                .checked_mul(n)
                .expect("GRS clean screen: coefficient area overflow");
            let mut coefficients = algebra::reserved(area, "GRS clean screen coefficients")?;
            coefficients.resize(area, Elem::<F>::ZERO);
            let mut message = alloc::vec![Elem::<F>::ZERO; k];
            let mut word = alloc::vec![Elem::<F>::ZERO; n];
            for source in 0..k {
                message[source] = Elem::<F>::ONE;
                encoder.encode_into(&message, &mut word, &mut self.scalar)?;
                for (output, &coefficient) in word.iter().enumerate() {
                    coefficients[output * k + source] = coefficient;
                }
                message[source] = Elem::<F>::ZERO;
            }
            let parity_matrix = ChunkedMatrix::from_source_major(&coefficients, k, &parity_rows);
            let parity_vecs = parity_rows
                .iter()
                .map(|&r| coefficients[r * k..(r + 1) * k].to_vec())
                .collect();
            (parity_matrix, parity_vecs)
        };
        self.clean_screen = Some(CachedCleanScreen {
            code_identity: Arc::clone(&code.identity),
            info_indices,
            parity_rows,
            parity_matrix,
            parity_vecs,
        });
        Ok(())
    }
}

/// Explicit quadratic coefficient preparation for repeated shard encoding.
/// Identity rows copy directly; non-identity rows are evaluated through `fgf`'s
/// tiled multi-output matrix kernels, or, for binary fields prepared with
/// [`ShardEncoder::new_binary`], through an additive-FFT schedule when the
/// support admits one. This is an opt-in materialization, not the default
/// scalar encoder representation.
pub struct ShardEncoder<'a, F: FieldBuffer> {
    code: &'a GrsCode<F>,
    identity_rows: Vec<(usize, usize)>,
    parity_rows: Vec<usize>,
    parity_matrix: ops::CoeffMatrix<F>,
    parity_vecs: Vec<ops::CoeffVec<F>>,
    additive: Option<Box<dyn AdditiveParity<F>>>,
}
impl<F: FieldBuffer> core::fmt::Debug for ShardEncoder<'_, F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ShardEncoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.k)
            .field("identity_rows", &self.identity_rows.len())
            .field("parity_rows", &self.parity_rows.len())
            .field("additive_fft", &self.additive.is_some())
            .finish()
    }
}
impl<'a, F: BinaryField + FieldBuffer> ShardEncoder<'a, F> {
    /// As [`ShardEncoder::new`], additionally preparing an additive-FFT parity
    /// schedule when the code has the bit-prefix support of
    /// [`GrsCode::indexed`] without infinity, the encoder is systematic on
    /// coordinates `0..k` in order, `k` is even, and the schedule's estimated
    /// cost is clearly below the dense prepared matrix. Encoded bytes are
    /// identical either way; [`ShardEncoder::uses_additive_fft`] reports the
    /// route taken.
    pub fn new_binary<E>(encoder: &'a E) -> Result<Self, Error>
    where
        E: Encoder<Code = GrsCode<F>, Workspace = Workspace<F>, Error = Error>,
    {
        let mut prepared = Self::new(encoder)?;
        prepared.additive = AdditiveEncoder::plan(prepared.code, &prepared.identity_rows)
            .map(|schedule| Box::new(schedule) as Box<dyn AdditiveParity<F>>);
        Ok(prepared)
    }
}
impl<'a, F: FieldBuffer> ShardEncoder<'a, F> {
    /// The code whose parameters this shard encoder borrows.
    pub fn code(&self) -> &GrsCode<F> {
        self.code
    }
    /// Codeword coordinates produced by non-identity linear combinations.
    pub fn parity_rows(&self) -> &[usize] {
        &self.parity_rows
    }
    /// Whether parity rows are evaluated through an additive-FFT schedule
    /// rather than the dense prepared matrix.
    pub fn uses_additive_fft(&self) -> bool {
        self.additive.is_some()
    }
    /// Materialize the selected message map once, separating identity rows from
    /// prepared multi-output parity rows.
    pub fn new<E>(encoder: &'a E) -> Result<Self, Error>
    where
        E: Encoder<Code = GrsCode<F>, Workspace = Workspace<F>, Error = Error>,
    {
        let code = encoder.code();
        let area = code
            .k
            .checked_mul(code.length())
            .expect("GRS shard encoder: coefficient area overflow");
        let mut coefficients = algebra::reserved(area, "GRS shard coefficients")?;
        coefficients.resize(area, Elem::<F>::ZERO);
        let mut message = alloc::vec![Elem::<F>::ZERO; code.k];
        let mut word = alloc::vec![Elem::<F>::ZERO; code.length()];
        let mut workspace = encoder.encoder_workspace()?;
        for source in 0..code.k {
            message[source] = Elem::<F>::ONE;
            encoder.encode_into(&message, &mut word, &mut workspace)?;
            for (output, &coefficient) in word.iter().enumerate() {
                coefficients[output * code.k + source] = coefficient;
            }
            message[source] = Elem::<F>::ZERO;
        }
        let mut identity_rows = Vec::new();
        let mut parity_rows = Vec::new();
        for (row, coeffs) in coefficients.chunks_exact(code.k).enumerate() {
            if let Some(src) = find_identity_source(coeffs) {
                identity_rows.push((row, src));
            } else {
                parity_rows.push(row);
            }
        }
        let parity_matrix = build_source_major(&coefficients, code.k, &parity_rows);
        let parity_vecs = parity_rows
            .iter()
            .map(|&r| ops::CoeffVec::new(&coefficients[r * code.k..(r + 1) * code.k]))
            .collect();
        Ok(Self {
            code,
            identity_rows,
            parity_rows,
            parity_matrix,
            parity_vecs,
            additive: None,
        })
    }
    /// Encode equal-length rows. All geometry is validated before any write.
    /// Whole-element empty payloads are valid. Destinations cannot alias inputs.
    pub fn encode_into(&self, sources: &[&[u8]], outputs: &mut [&mut [u8]]) {
        assert_eq!(sources.len(), self.code.k, "GRS shard encode: source count");
        assert_eq!(
            outputs.len(),
            self.code.length(),
            "GRS shard encode: output count"
        );
        let bytes = sources[0].len();
        assert!(
            bytes.is_multiple_of(F::BYTES),
            "GRS shard encode: partial symbol"
        );
        assert!(
            sources.iter().all(|row| row.len() == bytes),
            "GRS shard encode: unequal source lengths"
        );
        assert!(
            outputs.iter().all(|row| row.len() == bytes),
            "GRS shard encode: unequal output lengths"
        );
        for &(out_row, src_row) in &self.identity_rows {
            ops::canonicalize_into::<F>(outputs[out_row], sources[src_row]);
        }
        let p = self.parity_rows.len();
        if p > 0 && bytes > 0 {
            if let Some(schedule) = &self.additive {
                let parity_rows = &self.parity_rows;
                schedule.encode(sources, bytes, &mut |index, offset, row| {
                    outputs[parity_rows[index]][offset..offset + row.len()].copy_from_slice(row);
                });
                return;
            }
            eval_dense_tiled_matrix(
                &self.parity_matrix,
                &self.parity_vecs,
                &self.parity_rows,
                sources,
                outputs,
                bytes,
            );
        }
    }
    /// Encode only the non-identity (parity) rows into caller-owned slices,
    /// avoiding systematic source copies. `parities` must have length
    /// [`Self::parity_rows`].len().
    pub fn encode_parity_into(&self, sources: &[&[u8]], parities: &mut [&mut [u8]]) {
        assert_eq!(
            sources.len(),
            self.code.k,
            "GRS shard parity encode: source count"
        );
        assert_eq!(
            parities.len(),
            self.parity_rows.len(),
            "GRS shard parity encode: parity count"
        );
        let bytes = sources[0].len();
        assert!(
            bytes.is_multiple_of(F::BYTES),
            "GRS shard parity encode: partial symbol"
        );
        assert!(
            sources.iter().all(|row| row.len() == bytes),
            "GRS shard parity encode: unequal source lengths"
        );
        assert!(
            parities.iter().all(|row| row.len() == bytes),
            "GRS shard parity encode: unequal parity lengths"
        );
        let p = self.parity_rows.len();
        if p > 0 && bytes > 0 {
            if let Some(schedule) = &self.additive {
                schedule.encode(sources, bytes, &mut |index, offset, row| {
                    parities[index][offset..offset + row.len()].copy_from_slice(row);
                });
                return;
            }
            eval_tiled_matrix_direct(&self.parity_matrix, sources, parities, bytes);
        }
    }
    /// Encode only the non-identity (parity) rows directly into a contiguous
    /// row-major slab (`parity_rows().len() * bytes`), avoiding both systematic
    /// copies and intermediate tile staging.
    pub fn encode_parity_contiguous_into(&self, sources: &[&[u8]], parity_slab: &mut [u8]) {
        assert_eq!(
            sources.len(),
            self.code.k,
            "GRS shard parity encode: source count"
        );
        let bytes = sources[0].len();
        assert!(
            bytes.is_multiple_of(F::BYTES),
            "GRS shard parity encode: partial symbol"
        );
        assert!(
            sources.iter().all(|row| row.len() == bytes),
            "GRS shard parity encode: unequal source lengths"
        );
        let p = self.parity_rows.len();
        assert_eq!(
            parity_slab.len(),
            p * bytes,
            "GRS shard parity encode: slab length"
        );
        if p > 0 && bytes > 0 {
            if let Some(schedule) = &self.additive {
                schedule.encode(sources, bytes, &mut |index, offset, row| {
                    let start = index * bytes + offset;
                    parity_slab[start..start + row.len()].copy_from_slice(row);
                });
                return;
            }
            eval_contiguous_matrix::<F>(parity_slab, bytes, &self.parity_matrix, sources);
            ops::canonicalize_assign::<F>(parity_slab);
        }
    }
}

fn geometry<F: FieldBuffer>(
    code: &GrsCode<F>,
    received: &[&[u8]],
    out: &[&mut [u8]],
    workspace: &BatchWorkspace<F>,
) -> usize {
    assert_eq!(
        received.len(),
        code.length(),
        "GRS shard decode: input count"
    );
    assert_eq!(out.len(), code.length(), "GRS shard decode: output count");
    workspace.scalar.check(code);
    let bytes = received[0].len();
    assert!(
        bytes.is_multiple_of(F::BYTES),
        "GRS shard decode: partial symbol"
    );
    assert!(
        received.iter().all(|row| row.len() == bytes),
        "GRS shard decode: unequal source lengths"
    );
    assert!(
        out.iter().all(|row| row.len() == bytes),
        "GRS shard decode: unequal output lengths"
    );
    bytes / F::BYTES
}
fn read_column<F: FieldBuffer>(rows: &[&[u8]], column: usize, values: &mut [Elem<F>]) {
    let start = column * F::BYTES;
    for (row, value) in rows.iter().zip(values) {
        *value = F::decode(&row[start..start + F::BYTES]);
    }
}
fn write_column<F: FieldBuffer>(rows: &mut [&mut [u8]], column: usize, values: &[Elem<F>]) {
    let start = column * F::BYTES;
    for (row, &value) in rows.iter_mut().zip(values) {
        F::encode(&mut row[start..start + F::BYTES], value);
    }
}

impl<F: FieldBuffer> GrsCode<F> {
    /// Decode independently by column. Data failures are column statuses. A
    /// resource error returns early with later statuses NotProcessed; earlier
    /// committed columns remain. Failed columns are never written.
    pub fn decode_shards_into(
        &self,
        received: &[&[u8]],
        erased: &[usize],
        out: &mut [&mut [u8]],
        statuses: &mut [ColumnStatus],
        workspace: &mut BatchWorkspace<F>,
    ) -> Result<(), Error> {
        let columns = geometry(self, received, out, workspace);
        assert_eq!(statuses.len(), columns, "GRS shard decode: status count");
        algebra::mark_erasures(erased, &mut workspace.scalar.erased);
        statuses.fill(ColumnStatus::NotProcessed);
        if columns == 0 {
            return Ok(());
        }
        // Fast clean-column screen when there are no erasures: verify all
        // parity rows in one SIMD matrix pass and only invoke the scalar
        // decoder on columns that actually disagree.
        if erased.is_empty() && self.k < self.length() {
            workspace.bind_clean_screen(self)?;
            let bytes = columns * F::BYTES;
            let screen = workspace.clean_screen.as_ref().expect("bound clean screen");
            let all_ok = check_rows_against_received::<F>(
                &screen.parity_matrix,
                &screen.parity_vecs,
                &screen.parity_rows,
                &screen.info_indices,
                received,
                bytes,
                columns,
                &mut workspace.tile_buf,
                &mut workspace.row_buf,
                &mut workspace.col_ok,
            );
            if all_ok {
                for (dst, &src) in out.iter_mut().zip(received) {
                    ops::canonicalize_into::<F>(dst, src);
                }
                statuses.fill(ColumnStatus::Decoded(DecodeReport {
                    errors: 0,
                    erasures: 0,
                }));
                return Ok(());
            }
            let clean_report = DecodeReport {
                errors: 0,
                erasures: 0,
            };
            for column in 0..columns {
                if workspace.col_ok[column] {
                    read_column::<F>(received, column, &mut workspace.input);
                    write_column::<F>(out, column, &workspace.input);
                    statuses[column] = ColumnStatus::Decoded(clean_report);
                    continue;
                }
                read_column::<F>(received, column, &mut workspace.input);
                match UniqueDecoder::decode_into(
                    self,
                    &workspace.input,
                    erased,
                    &mut workspace.output,
                    &mut workspace.scalar,
                ) {
                    Ok(report) => {
                        write_column::<F>(out, column, &workspace.output);
                        statuses[column] = ColumnStatus::Decoded(report);
                    }
                    Err(error @ Error::Allocation { .. }) => return Err(error),
                    Err(error) => statuses[column] = ColumnStatus::Failed(error),
                }
            }
            return Ok(());
        }
        for (column, status) in statuses.iter_mut().enumerate().take(columns) {
            read_column::<F>(received, column, &mut workspace.input);
            match UniqueDecoder::decode_into(
                self,
                &workspace.input,
                erased,
                &mut workspace.output,
                &mut workspace.scalar,
            ) {
                Ok(report) => {
                    write_column::<F>(out, column, &workspace.output);
                    *status = ColumnStatus::Decoded(report);
                }
                Err(error @ Error::Allocation { .. }) => return Err(error),
                Err(error) => *status = ColumnStatus::Failed(error),
            }
        }
        Ok(())
    }
}
impl<F: FieldBuffer> RecoveryPlan<'_, F> {
    /// Reuse fixed support across shard columns, including optional surplus
    /// validation. Surviving rows are copied canonically and erased rows are
    /// reconstructed. A column rejected by the surplus check keeps its prior
    /// output bytes and is counted in [`ShardRecoveryReport::failed_columns`].
    pub fn recover_shards_into(
        &self,
        received: &[&[u8]],
        out: &mut [&mut [u8]],
        workspace: &mut BatchWorkspace<F>,
    ) -> Result<ShardRecoveryReport, Error> {
        let columns = geometry(self.code(), received, out, workspace);
        workspace.col_ok.clear();
        let mut report = ShardRecoveryReport {
            filled: self.filled,
            failed_columns: 0,
        };
        if columns == 0 {
            return Ok(report);
        }
        workspace.bind_recovery(self)?;
        let bytes = columns * F::BYTES;
        let cached = workspace.recovery.as_ref().expect("bound recovery");
        let (
            is_info,
            contiguous_info,
            missing_matrix,
            missing_vecs,
            surplus_rows,
            surplus_matrix,
            surplus_vecs,
        ) = match &cached.backend {
            RecoveryBackend::Additive(schedule) => {
                if self.check_surplus {
                    workspace.col_ok.resize(columns, true);
                }
                let missing_rows = &cached.missing_rows;
                schedule.recover(
                    received,
                    bytes,
                    self.check_surplus.then_some(&mut workspace.col_ok[..]),
                    &mut workspace.additive_scratch,
                    &mut |index, offset, row, mask| {
                        let dst = &mut out[missing_rows[index]][offset..offset + row.len()];
                        write_masked::<F>(dst, row, mask);
                    },
                );
                report.failed_columns = workspace.col_ok.iter().filter(|&&ok| !ok).count();
                let mask = (report.failed_columns > 0).then_some(&workspace.col_ok[..]);
                for (row, dst) in out.iter_mut().enumerate() {
                    if self.erased[row] {
                        continue;
                    }
                    match mask {
                        None => ops::canonicalize_into::<F>(dst, received[row]),
                        Some(mask) => {
                            let lanes = dst
                                .chunks_exact_mut(F::BYTES)
                                .zip(received[row].chunks_exact(F::BYTES));
                            for ((lane, source), &ok) in lanes.zip(mask) {
                                if ok {
                                    ops::canonicalize_into::<F>(lane, source);
                                }
                            }
                        }
                    }
                }
                if report.failed_columns == 0 {
                    workspace.col_ok.clear();
                }
                return Ok(report);
            }
            RecoveryBackend::Dense {
                is_info,
                contiguous_info,
                missing_matrix,
                missing_vecs,
                surplus_rows,
                surplus_matrix,
                surplus_vecs,
            } => (
                is_info,
                *contiguous_info,
                missing_matrix,
                missing_vecs,
                surplus_rows,
                surplus_matrix,
                surplus_vecs,
            ),
        };
        let all_ok = !self.check_surplus
            || check_rows_against_received::<F>(
                surplus_matrix,
                surplus_vecs,
                surplus_rows,
                self.information_set(),
                received,
                bytes,
                columns,
                &mut workspace.tile_buf,
                &mut workspace.row_buf,
                &mut workspace.col_ok,
            );
        if all_ok {
            for (row, dst) in out.iter_mut().enumerate() {
                if !self.erased[row] {
                    ops::canonicalize_into::<F>(dst, received[row]);
                }
            }
            eval_tiled_matrix(
                missing_matrix,
                missing_vecs,
                &cached.missing_rows,
                received,
                self.information_set(),
                contiguous_info,
                out,
                bytes,
                &mut workspace.tile_buf,
            );
            workspace.col_ok.clear();
            return Ok(report);
        }
        workspace.row_buf.resize(bytes, 0);
        let mut missing_idx = 0;
        for (row, dst) in out.iter_mut().enumerate() {
            if is_info[row] || !self.erased[row] {
                ops::canonicalize_into::<F>(&mut workspace.row_buf, received[row]);
            } else {
                debug_assert_eq!(cached.missing_rows[missing_idx], row);
                eval_gather_row::<F>(
                    &mut workspace.row_buf,
                    &missing_vecs[missing_idx],
                    received,
                    self.information_set(),
                );
                missing_idx += 1;
                ops::canonicalize_assign::<F>(&mut workspace.row_buf);
            }
            for (col, &ok) in workspace.col_ok.iter().enumerate() {
                if ok {
                    let start = col * F::BYTES;
                    dst[start..start + F::BYTES]
                        .copy_from_slice(&workspace.row_buf[start..start + F::BYTES]);
                }
            }
        }
        debug_assert_eq!(missing_idx, cached.missing_rows.len());
        report.failed_columns = workspace.col_ok.iter().filter(|&&ok| !ok).count();
        Ok(report)
    }
    /// Recover only the erased rows directly into a contiguous row-major slab
    /// (`filled * bytes`, ordered by ascending erased coordinate index),
    /// avoiding surviving-row copies and intermediate tile staging. A column
    /// rejected by the surplus check keeps its prior slab bytes and is counted
    /// in [`ShardRecoveryReport::failed_columns`].
    pub fn recover_missing_contiguous_into(
        &self,
        received: &[&[u8]],
        missing_slab: &mut [u8],
        workspace: &mut BatchWorkspace<F>,
    ) -> Result<ShardRecoveryReport, Error> {
        let code = self.code();
        assert_eq!(
            received.len(),
            code.length(),
            "GRS shard recover missing: input count"
        );
        workspace.scalar.check(code);
        let bytes = received[0].len();
        assert!(
            bytes.is_multiple_of(F::BYTES),
            "GRS shard recover missing: partial symbol"
        );
        assert!(
            received.iter().all(|row| row.len() == bytes),
            "GRS shard recover missing: unequal source lengths"
        );
        assert_eq!(
            missing_slab.len(),
            self.filled * bytes,
            "GRS shard recover missing: slab length"
        );
        workspace.col_ok.clear();
        let mut report = ShardRecoveryReport {
            filled: self.filled,
            failed_columns: 0,
        };
        let columns = bytes / F::BYTES;
        if columns == 0 {
            return Ok(report);
        }
        workspace.bind_recovery(self)?;
        let cached = workspace.recovery.as_ref().expect("bound recovery");
        let (
            contiguous_info,
            missing_matrix,
            missing_vecs,
            surplus_rows,
            surplus_matrix,
            surplus_vecs,
        ) = match &cached.backend {
            RecoveryBackend::Additive(schedule) => {
                if self.check_surplus {
                    workspace.col_ok.resize(columns, true);
                }
                schedule.recover(
                    received,
                    bytes,
                    self.check_surplus.then_some(&mut workspace.col_ok[..]),
                    &mut workspace.additive_scratch,
                    &mut |index, offset, row, mask| {
                        let start = index * bytes + offset;
                        write_masked::<F>(&mut missing_slab[start..start + row.len()], row, mask);
                    },
                );
                report.failed_columns = workspace.col_ok.iter().filter(|&&ok| !ok).count();
                if report.failed_columns == 0 {
                    workspace.col_ok.clear();
                }
                return Ok(report);
            }
            RecoveryBackend::Dense {
                contiguous_info,
                missing_matrix,
                missing_vecs,
                surplus_rows,
                surplus_matrix,
                surplus_vecs,
                ..
            } => (
                *contiguous_info,
                missing_matrix,
                missing_vecs,
                surplus_rows,
                surplus_matrix,
                surplus_vecs,
            ),
        };
        let all_ok = !self.check_surplus
            || check_rows_against_received::<F>(
                surplus_matrix,
                surplus_vecs,
                surplus_rows,
                self.information_set(),
                received,
                bytes,
                columns,
                &mut workspace.tile_buf,
                &mut workspace.row_buf,
                &mut workspace.col_ok,
            );
        if all_ok {
            if self.filled > 0 {
                eval_selected_contiguous_matrix::<F>(
                    missing_slab,
                    bytes,
                    missing_matrix,
                    received,
                    self.information_set(),
                    contiguous_info,
                );
                ops::canonicalize_assign::<F>(missing_slab);
            }
            workspace.col_ok.clear();
            return Ok(report);
        }
        workspace.row_buf.resize(bytes, 0);
        for (out_idx, missing_vec) in missing_vecs.iter().enumerate() {
            eval_gather_row::<F>(
                &mut workspace.row_buf,
                missing_vec,
                received,
                self.information_set(),
            );
            ops::canonicalize_assign::<F>(&mut workspace.row_buf);
            let dst = &mut missing_slab[out_idx * bytes..(out_idx + 1) * bytes];
            for (col, &ok) in workspace.col_ok.iter().enumerate() {
                if ok {
                    let start = col * F::BYTES;
                    dst[start..start + F::BYTES]
                        .copy_from_slice(&workspace.row_buf[start..start + F::BYTES]);
                }
            }
        }
        report.failed_columns = workspace.col_ok.iter().filter(|&&ok| !ok).count();
        Ok(report)
    }
}
