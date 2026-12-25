//! Coefficient and ordered systematic message maps.
use crate::{
    algebra,
    code::{GrsCode, ProjectivePoint},
    error::Error,
    syndrome::SyndromeDecoder,
};
use alloc::{sync::Arc, vec::Vec};
use fgf::{Elem, FieldBuffer, ops};
use linear_code::code::{Code, Dimension, Encoder, Membership};
use poly_ring::{
    eval::{DomainScratch, EvaluationDomain, MultipointScratch, evaluate_multipoint_into},
    poly::Polynomial,
};
use structmat::Cauchy;

const MAX_PREPARED_PARITY_BYTES: usize = 65_536;

fn padded_row_bytes<F: FieldBuffer>(elems: usize) -> usize {
    let logical = elems * F::BYTES;
    if F::BYTES <= 64 && 64usize.is_multiple_of(F::BYTES) {
        logical.next_multiple_of(64)
    } else {
        logical
    }
}

fn fill_zero_lanes<F: FieldBuffer>(tail: &mut [u8]) {
    for lane in tail.chunks_exact_mut(F::BYTES) {
        F::encode(lane, Elem::<F>::ZERO);
    }
}

/// Bounded packed Cauchy map from ordered affine information symbols directly
/// to affine parity symbols, avoiding per-call polynomial interpolation.
#[derive(Debug)]
pub(crate) struct PreparedParityMap {
    logical_row: usize,
    padded_row: usize,
    pub(crate) parity_coords: Vec<usize>,
    rows: Vec<u8>,
}

impl PreparedParityMap {
    fn try_build<F: FieldBuffer>(
        code: &GrsCode<F>,
        information: &[usize],
        info_points: &[Elem<F>],
        domain: &EvaluationDomain<F>,
        parity_coords: &[usize],
        parity_points: &[Elem<F>],
    ) -> Result<Option<Self>, Error> {
        let k = information.len();
        let p = parity_coords.len();
        if k == 0 || p == 0 || k > MAX_PREPARED_PARITY_BYTES / F::BYTES {
            return Ok(None);
        }
        let logical_row = k * F::BYTES;
        let padded_row = padded_row_bytes::<F>(k);
        let Some(total_bytes) = p.checked_mul(padded_row) else {
            return Ok(None);
        };
        if total_bytes > MAX_PREPARED_PARITY_BYTES {
            return Ok(None);
        }
        let vanishing = domain.vanishing_polynomial()?;
        let derivative = vanishing.formal_derivative()?;
        let mut scratch = MultipointScratch::new();
        let mut w_parity = algebra::reserved(p, "GRS parity vanishing eval")?;
        evaluate_multipoint_into(&mut w_parity, &vanishing, parity_points, &mut scratch)?;
        let mut wp_info = algebra::reserved(k, "GRS info derivative eval")?;
        evaluate_multipoint_into(&mut wp_info, &derivative, info_points, &mut scratch)?;
        let mut row_scales = algebra::reserved(p, "GRS prepared parity row scales")?;
        row_scales.extend(
            parity_coords
                .iter()
                .zip(&w_parity)
                .map(|(&coord, &wx)| code.scales[coord] * wx),
        );
        let mut col_scales = algebra::reserved(k, "GRS prepared parity col scales")?;
        col_scales.extend(
            information
                .iter()
                .zip(&wp_info)
                .map(|(&coord, &wy)| code.scales[coord] * wy),
        );
        algebra::invert_in_place(&mut col_scales, "GRS prepared parity col invert")?;
        let desc = Cauchy::from_points(parity_points, info_points)
            .expect("distinct GRS parity and info points")
            .with_scales(&row_scales, &col_scales)
            .expect("nonzero GRS scales and derivatives");
        let mut flat = algebra::reserved(p * k, "GRS prepared parity coeffs")?;
        flat.resize(p * k, Elem::<F>::ZERO);
        desc.materialize_into(&mut flat);
        let mut rows = algebra::reserved(total_bytes, "GRS prepared parity packed")?;
        rows.resize(total_bytes, 0);
        for (row_dst, row_src) in rows.chunks_exact_mut(padded_row).zip(flat.chunks_exact(k)) {
            ops::pack::<F>(&mut row_dst[..logical_row], row_src);
            fill_zero_lanes::<F>(&mut row_dst[logical_row..]);
        }
        Ok(Some(Self {
            logical_row,
            padded_row,
            parity_coords: parity_coords.to_vec(),
            rows,
        }))
    }

    pub(crate) fn eval_into<F: FieldBuffer>(
        &self,
        info_symbols: &[Elem<F>],
        dst: &mut [Elem<F>],
        msg_buf: &mut Vec<u8>,
    ) {
        if msg_buf.len() < self.padded_row {
            msg_buf.resize(self.padded_row, 0);
        }
        let packed = &mut msg_buf[..self.padded_row];
        ops::pack::<F>(&mut packed[..self.logical_row], info_symbols);
        fill_zero_lanes::<F>(&mut packed[self.logical_row..]);
        for (row_bytes, &coord) in self
            .rows
            .chunks_exact(self.padded_row)
            .zip(&self.parity_coords)
        {
            dst[coord] = ops::dot_product::<F>(row_bytes, packed);
        }
    }

    /// Unpack one parity row (indexed into `parity_coords`) into `dst` (length `k`).
    pub(crate) fn decode_row_into<F: FieldBuffer>(&self, row_idx: usize, dst: &mut [Elem<F>]) {
        let k = self.logical_row / F::BYTES;
        debug_assert_eq!(dst.len(), k);
        let start = row_idx * self.padded_row;
        let row_bytes = &self.rows[start..start + self.logical_row];
        for (slot, lane) in dst.iter_mut().zip(row_bytes.chunks_exact(F::BYTES)) {
            *slot = F::decode(lane);
        }
    }
}

/// Materialize the affine systematic map from `info_coords` to `target_coords`
/// directly in source-major `(k × p)` order via the transposed scaled Cauchy
/// matrix `(info_points, target_points)`. Negating the target scale axis turns
/// `1 / (y_j - x_i)` into `1 / (x_i - y_j)` uniformly in both characteristic 2
/// and odd characteristic.
pub(crate) fn affine_parity_source_major<F: FieldBuffer>(
    code: &GrsCode<F>,
    info_coords: &[usize],
    info_points: &[Elem<F>],
    domain: &EvaluationDomain<F>,
    target_coords: &[usize],
    target_points: &[Elem<F>],
) -> Result<Vec<Elem<F>>, Error> {
    let k = info_coords.len();
    let p = target_coords.len();
    if p == 0 {
        return Ok(Vec::new());
    }
    let area = k
        .checked_mul(p)
        .expect("GRS parity matrix: coefficient area overflow");
    let vanishing = domain.vanishing_polynomial()?;
    let derivative = vanishing.formal_derivative()?;
    let mut scratch = MultipointScratch::new();
    let mut w_target = algebra::reserved(p, "GRS target vanishing eval")?;
    evaluate_multipoint_into(&mut w_target, &vanishing, target_points, &mut scratch)?;
    let mut wp_info = algebra::reserved(k, "GRS info derivative eval")?;
    evaluate_multipoint_into(&mut wp_info, &derivative, info_points, &mut scratch)?;
    let mut neg_target_scales = algebra::reserved(p, "GRS target Cauchy scales")?;
    neg_target_scales.extend(
        target_coords
            .iter()
            .zip(&w_target)
            .map(|(&coord, &wx)| -(code.scales[coord] * wx)),
    );
    let mut info_scales = algebra::reserved(k, "GRS info Cauchy scales")?;
    info_scales.extend(
        info_coords
            .iter()
            .zip(&wp_info)
            .map(|(&coord, &wy)| code.scales[coord] * wy),
    );
    algebra::invert_in_place(&mut info_scales, "GRS info scale batch invert")?;
    let desc = Cauchy::from_points(info_points, target_points)
        .expect("distinct GRS info and target points")
        .with_scales(&info_scales, &neg_target_scales)
        .expect("nonzero GRS scales and derivatives");
    let mut source_major = algebra::reserved(area, "GRS affine parity source major")?;
    source_major.resize(area, Elem::<F>::ZERO);
    desc.materialize_into(&mut source_major);
    Ok(source_major)
}

#[derive(Debug)]
pub(crate) struct OwnedSystematic<F: FieldBuffer> {
    pub(crate) finite: Vec<(usize, usize)>,
    pub(crate) infinity: Option<(usize, usize)>,
    pub(crate) domain: Option<EvaluationDomain<F>>,
    pub(crate) vanishing: Polynomial<F>,
}

impl<F: FieldBuffer> OwnedSystematic<F> {
    pub(crate) fn new(code: &GrsCode<F>, information: &[usize]) -> Result<Self, Error> {
        let mut finite = Vec::with_capacity(code.k);
        let mut points = Vec::with_capacity(code.k);
        let mut infinity = None;
        for (position, &index) in information.iter().enumerate() {
            match code.points[index] {
                ProjectivePoint::Finite(x) => {
                    finite.push((position, index));
                    points.push(x);
                }
                ProjectivePoint::Infinity => infinity = Some((position, index)),
            }
        }
        let vanishing = if infinity.is_some() {
            algebra::vanishing(&points)?
        } else {
            Polynomial::zero()
        };
        let domain = if points.is_empty() {
            None
        } else {
            Some(EvaluationDomain::arbitrary(points)?)
        };
        Ok(Self {
            finite,
            infinity,
            domain,
            vanishing,
        })
    }

    pub(crate) fn polynomial(
        &self,
        code: &GrsCode<F>,
        values: &[Elem<F>],
        coordinate_order: bool,
        scratch_values: &mut Vec<Elem<F>>,
        domain_scratch: &mut DomainScratch<F>,
    ) -> Result<Polynomial<F>, Error> {
        scratch_values.clear();
        for &(position, index) in &self.finite {
            scratch_values
                .push(values[if coordinate_order { index } else { position }] / code.scales[index]);
        }
        let mut polynomial = match &self.domain {
            Some(domain) => domain.interpolate(scratch_values, domain_scratch)?,
            None => Polynomial::zero(),
        };
        if let Some((position, index)) = self.infinity {
            let top = values[if coordinate_order { index } else { position }] / code.scales[index];
            polynomial.add_scaled_assign(top, &self.vanishing)?;
        }
        Ok(polynomial)
    }
}

#[derive(Debug)]
pub(crate) struct BoundCode<F: FieldBuffer> {
    pub(crate) identity: Arc<()>,
    pub(crate) finite_indices: Vec<usize>,
    pub(crate) finite_points: Vec<Elem<F>>,
    pub(crate) infinity: Option<usize>,
    pub(crate) default_sys: Option<OwnedSystematic<F>>,
    pub(crate) full_affine: Option<(EvaluationDomain<F>, Polynomial<F>)>,
    /// Prepared on first errors-only decode; `Some(None)` when ineligible.
    pub(crate) syndrome: Option<Option<SyndromeDecoder<F>>>,
}

/// Reusable capacities and transient state; compatible across same-shape codes.
#[derive(Debug)]
pub struct Workspace<F: FieldBuffer> {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) candidate: Vec<Elem<F>>,
    pub(crate) values: Vec<Elem<F>>,
    pub(crate) points: Vec<Elem<F>>,
    pub(crate) erased: Vec<bool>,
    pub(crate) domain: DomainScratch<F>,
    pub(crate) multipoint: MultipointScratch<F>,
    pub(crate) eval_values: Vec<Elem<F>>,
    pub(crate) sys_msg_buf: Vec<u8>,
    pub(crate) bound: Option<BoundCode<F>>,
}
impl<F: FieldBuffer> Workspace<F> {
    /// Reserve scratch for one code geometry. No zero-allocation execution
    /// promise is made for the underlying polynomial routines.
    pub fn new(code: &GrsCode<F>) -> Result<Self, Error> {
        let n = code.length();
        let mut candidate = algebra::reserved(n, "GRS candidate")?;
        candidate.resize(n, Elem::<F>::ZERO);
        let mut erased = algebra::reserved(n, "GRS erasure mask")?;
        erased.resize(n, false);
        let mut ws = Self {
            n,
            k: code.k,
            candidate,
            erased,
            values: algebra::reserved(n, "GRS values")?,
            points: algebra::reserved(n, "GRS points")?,
            domain: DomainScratch::new(),
            multipoint: MultipointScratch::new(),
            eval_values: algebra::reserved(n, "GRS eval values")?,
            sys_msg_buf: Vec::new(),
            bound: None,
        };
        ws.bind(code)?;
        Ok(ws)
    }
    pub(crate) fn check(&self, code: &GrsCode<F>) {
        assert_eq!(
            (self.n, self.k),
            (code.length(), code.k),
            "GRS workspace: incompatible geometry"
        );
    }
    pub(crate) fn bind(&mut self, code: &GrsCode<F>) -> Result<(), Error> {
        if self
            .bound
            .as_ref()
            .is_some_and(|b| Arc::ptr_eq(&b.identity, &code.identity))
        {
            return Ok(());
        }
        let mut finite_indices = algebra::reserved(code.length(), "GRS finite indices")?;
        let mut finite_points = algebra::reserved(code.length(), "GRS finite points")?;
        let mut infinity = None;
        for (i, point) in code.points.iter().enumerate() {
            match point {
                ProjectivePoint::Finite(x) => {
                    finite_indices.push(i);
                    finite_points.push(*x);
                }
                ProjectivePoint::Infinity => infinity = Some(i),
            }
        }
        self.bound = Some(BoundCode {
            identity: Arc::clone(&code.identity),
            finite_indices,
            finite_points,
            infinity,
            default_sys: None,
            full_affine: None,
            syndrome: None,
        });
        Ok(())
    }
    pub(crate) fn ensure_default_sys(&mut self, code: &GrsCode<F>) -> Result<(), Error> {
        self.bind(code)?;
        let bound = self.bound.as_mut().expect("bound code");
        if bound.default_sys.is_none() {
            let indices: Vec<usize> = (0..code.k).collect();
            bound.default_sys = Some(OwnedSystematic::new(code, &indices)?);
        }
        Ok(())
    }
    pub(crate) fn ensure_full_affine(&mut self, code: &GrsCode<F>) -> Result<(), Error> {
        self.bind(code)?;
        let bound = self.bound.as_mut().expect("bound code");
        if bound.full_affine.is_none() && !bound.finite_points.is_empty() {
            let modulus = algebra::vanishing(&bound.finite_points)?;
            let domain = EvaluationDomain::arbitrary(bound.finite_points.clone())?;
            bound.full_affine = Some((domain, modulus));
        }
        Ok(())
    }
    /// The prepared syndrome decoder for `code`, when the code admits one.
    pub(crate) fn syndrome_decoder(
        &mut self,
        code: &GrsCode<F>,
    ) -> Result<Option<&mut SyndromeDecoder<F>>, Error> {
        self.bind(code)?;
        let bound = self.bound.as_mut().expect("bound code");
        if bound.syndrome.is_none() {
            bound.syndrome = Some(SyndromeDecoder::new(code)?);
        }
        Ok(bound
            .syndrome
            .as_mut()
            .expect("prepared syndrome slot")
            .as_mut())
    }
}

/// Low-degree-first, exactly-k coefficient encoder.
#[derive(Debug)]
pub struct CoefficientEncoder<'a, F: FieldBuffer> {
    code: &'a GrsCode<F>,
}
impl<F: FieldBuffer> GrsCode<F> {
    /// Prepare a reusable workspace for this code's geometry.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::new(self)
    }
    /// Select the polynomial coefficient message basis.
    pub fn coefficient_encoder(&self) -> CoefficientEncoder<'_, F> {
        CoefficientEncoder { code: self }
    }
    /// Select an ordered information set of exactly k coordinates.
    pub fn systematic(&self, information: &[usize]) -> Result<SystematicEncoder<'_, F>, Error> {
        SystematicEncoder::new(self, information)
    }
    /// Extract the k coefficients from a validated codeword. Output is unchanged
    /// on non-membership or resource failure.
    pub fn extract_coefficients_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Workspace<F>,
    ) -> Result<(), Error> {
        assert_eq!(word.len(), self.length(), "GRS extraction: word length");
        assert_eq!(out.len(), self.k, "GRS extraction: message length");
        workspace.check(self);
        workspace.ensure_default_sys(self)?;
        let polynomial = {
            let sys = workspace
                .bound
                .as_ref()
                .expect("bound code")
                .default_sys
                .as_ref()
                .expect("default systematic");
            sys.polynomial(
                self,
                word,
                true,
                &mut workspace.values,
                &mut workspace.domain,
            )?
        };
        algebra::evaluate(self, &polynomial, workspace)?;
        if workspace.candidate != word {
            return Err(Error::NotCodeword);
        }
        for (i, value) in out.iter_mut().enumerate() {
            *value = polynomial.coefficient(i);
        }
        Ok(())
    }
}
impl<F: FieldBuffer> CoefficientEncoder<'_, F> {
    /// Extract the k coefficients from a validated codeword. Output is unchanged
    /// on non-membership or resource failure.
    pub fn extract_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Workspace<F>,
    ) -> Result<(), Error> {
        self.code.extract_coefficients_into(word, out, workspace)
    }
}
impl<F: FieldBuffer> Encoder for CoefficientEncoder<'_, F> {
    type Code = GrsCode<F>;
    type Workspace = Workspace<F>;
    type Error = Error;
    fn code(&self) -> &Self::Code {
        self.code
    }
    fn encoder_workspace(&self) -> Result<Self::Workspace, Error> {
        Workspace::new(self.code)
    }
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Error> {
        assert_eq!(
            message.len(),
            self.code.dimension(),
            "GRS coefficient encode: message length"
        );
        assert_eq!(
            out.len(),
            self.code.length(),
            "GRS coefficient encode: output length"
        );
        workspace.check(self.code);
        let polynomial = Polynomial::from_coefficients(message)?;
        algebra::evaluate(self.code, &polynomial, workspace)?;
        out.copy_from_slice(&workspace.candidate);
        Ok(())
    }
}

/// A systematic message is the desired codeword symbols at these ordered
/// information coordinates, including its multipliers.
#[derive(Debug)]
pub struct SystematicEncoder<'a, F: FieldBuffer> {
    pub(crate) code: &'a GrsCode<F>,
    information: Vec<usize>,
    finite: Vec<(usize, usize)>,
    infinity: Option<(usize, usize)>,
    parity_finite: Vec<usize>,
    parity_points: Vec<Elem<F>>,
    parity_infinity: Option<usize>,
    domain: Option<EvaluationDomain<F>>,
    vanishing: Polynomial<F>,
    pub(crate) parity_map: Option<PreparedParityMap>,
}
impl<'a, F: FieldBuffer> SystematicEncoder<'a, F> {
    fn new(code: &'a GrsCode<F>, information: &[usize]) -> Result<Self, Error> {
        assert_eq!(
            information.len(),
            code.k,
            "GRS systematic: information count"
        );
        let mut seen = alloc::vec![false; code.length()];
        let mut finite = Vec::with_capacity(code.k);
        let mut points = Vec::with_capacity(code.k);
        let mut infinity = None;
        for (position, &index) in information.iter().enumerate() {
            assert!(
                index < code.length(),
                "GRS systematic: information coordinate {index}"
            );
            assert!(!seen[index], "GRS systematic: repeated coordinate {index}");
            seen[index] = true;
            match code.points[index] {
                ProjectivePoint::Finite(x) => {
                    finite.push((position, index));
                    points.push(x);
                }
                ProjectivePoint::Infinity => infinity = Some((position, index)),
            }
        }
        let mut parity_finite = Vec::with_capacity(code.length() - code.k);
        let mut parity_points = Vec::with_capacity(code.length() - code.k);
        let mut parity_infinity = None;
        for (index, &is_info) in seen.iter().enumerate() {
            if is_info {
                continue;
            }
            match code.points[index] {
                ProjectivePoint::Finite(x) => {
                    parity_finite.push(index);
                    parity_points.push(x);
                }
                ProjectivePoint::Infinity => parity_infinity = Some(index),
            }
        }
        let vanishing = if infinity.is_some() {
            algebra::vanishing(&points)?
        } else {
            Polynomial::zero()
        };
        let domain = if points.is_empty() {
            None
        } else {
            Some(EvaluationDomain::arbitrary(points.clone())?)
        };
        let parity_map = match (&domain, infinity, parity_infinity) {
            (Some(dom), None, None) => PreparedParityMap::try_build(
                code,
                information,
                &points,
                dom,
                &parity_finite,
                &parity_points,
            )?,
            _ => None,
        };
        Ok(Self {
            code,
            information: information.to_vec(),
            finite,
            infinity,
            parity_finite,
            parity_points,
            parity_infinity,
            domain,
            vanishing,
            parity_map,
        })
    }
    /// Ordered coordinates at which output equals the message exactly.
    pub fn information_set(&self) -> &[usize] {
        &self.information
    }
    /// Gather a systematic message from the information coordinates without
    /// verifying codeword membership, matching `linear-code`'s systematic
    /// extraction convention.
    pub fn extract_into(&self, word: &[Elem<F>], out: &mut [Elem<F>]) {
        assert_eq!(
            word.len(),
            self.code.length(),
            "GRS systematic extraction: word length"
        );
        assert_eq!(
            out.len(),
            self.code.k,
            "GRS systematic extraction: message length"
        );
        for (value, &index) in out.iter_mut().zip(&self.information) {
            *value = word[index];
        }
    }
    /// Gather a systematic message after verifying codeword membership.
    /// Output is unchanged on non-membership or resource failure.
    pub fn verify_and_extract_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Workspace<F>,
    ) -> Result<(), Error> {
        assert_eq!(
            word.len(),
            self.code.length(),
            "GRS systematic extraction: word length"
        );
        assert_eq!(
            out.len(),
            self.code.k,
            "GRS systematic extraction: message length"
        );
        workspace.check(self.code);
        let polynomial = self.polynomial(word, true, workspace)?;
        algebra::evaluate(self.code, &polynomial, workspace)?;
        if workspace.candidate != word {
            return Err(Error::NotCodeword);
        }
        for (value, &index) in out.iter_mut().zip(&self.information) {
            *value = word[index];
        }
        Ok(())
    }
    pub(crate) fn affine_source_major_for(
        &self,
        targets: &[usize],
    ) -> Result<Option<Vec<Elem<F>>>, Error> {
        if self.infinity.is_some() {
            return Ok(None);
        }
        let Some(domain) = &self.domain else {
            return Ok(None);
        };
        let mut target_points = algebra::reserved(targets.len(), "GRS target points")?;
        for &coord in targets {
            match self.code.points[coord] {
                ProjectivePoint::Finite(x) => target_points.push(x),
                ProjectivePoint::Infinity => return Ok(None),
            }
        }
        let mut info_points = algebra::reserved(self.information.len(), "GRS info points")?;
        for &coord in &self.information {
            match self.code.points[coord] {
                ProjectivePoint::Finite(x) => info_points.push(x),
                ProjectivePoint::Infinity => return Ok(None),
            }
        }
        affine_parity_source_major(
            self.code,
            &self.information,
            &info_points,
            domain,
            targets,
            &target_points,
        )
        .map(Some)
    }
    pub(crate) fn polynomial(
        &self,
        values: &[Elem<F>],
        coordinate_order: bool,
        workspace: &mut Workspace<F>,
    ) -> Result<Polynomial<F>, Error> {
        workspace.values.clear();
        for &(position, index) in &self.finite {
            workspace.values.push(
                values[if coordinate_order { index } else { position }] / self.code.scales[index],
            );
        }
        let mut polynomial = match &self.domain {
            Some(domain) => domain.interpolate(&workspace.values, &mut workspace.domain)?,
            None => Polynomial::zero(),
        };
        if let Some((position, index)) = self.infinity {
            let top =
                values[if coordinate_order { index } else { position }] / self.code.scales[index];
            polynomial.add_scaled_assign(top, &self.vanishing)?;
        }
        Ok(polynomial)
    }
}
impl<F: FieldBuffer> Encoder for SystematicEncoder<'_, F> {
    type Code = GrsCode<F>;
    type Workspace = Workspace<F>;
    type Error = Error;
    fn code(&self) -> &Self::Code {
        self.code
    }
    fn encoder_workspace(&self) -> Result<Self::Workspace, Error> {
        Workspace::new(self.code)
    }
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Error> {
        assert_eq!(
            message.len(),
            self.code.k,
            "GRS systematic encode: message length"
        );
        assert_eq!(
            out.len(),
            self.code.length(),
            "GRS systematic encode: output length"
        );
        workspace.check(self.code);
        for (&coord, &val) in self.information.iter().zip(message) {
            out[coord] = val;
        }
        if self.parity_finite.is_empty() && self.parity_infinity.is_none() {
            return Ok(());
        }
        if let Some(map) = &self.parity_map {
            map.eval_into(message, out, &mut workspace.sys_msg_buf);
            return Ok(());
        }
        let polynomial = self.polynomial(message, false, workspace)?;
        if !self.parity_points.is_empty() {
            evaluate_multipoint_into(
                &mut workspace.eval_values,
                &polynomial,
                &self.parity_points,
                &mut workspace.multipoint,
            )?;
            for (&coord, &val) in self.parity_finite.iter().zip(&workspace.eval_values) {
                out[coord] = self.code.scales[coord] * val;
            }
        }
        if let Some(inf) = self.parity_infinity {
            out[inf] = self.code.scales[inf] * polynomial.coefficient(self.code.k - 1);
        }
        Ok(())
    }
}
impl<F: FieldBuffer> Membership for GrsCode<F> {
    type Workspace = Workspace<F>;
    type Error = Error;
    fn membership_workspace(&self) -> Result<Self::Workspace, Error> {
        Workspace::new(self)
    }
    fn contains(&self, word: &[Elem<F>], workspace: &mut Workspace<F>) -> Result<bool, Error> {
        assert_eq!(word.len(), self.length(), "GRS membership: word length");
        workspace.check(self);
        if self.k == self.length() {
            return Ok(true);
        }
        workspace.ensure_default_sys(self)?;
        let polynomial = {
            let sys = workspace
                .bound
                .as_ref()
                .expect("bound code")
                .default_sys
                .as_ref()
                .expect("default systematic");
            sys.polynomial(
                self,
                word,
                true,
                &mut workspace.values,
                &mut workspace.domain,
            )?
        };
        algebra::evaluate(self, &polynomial, workspace)?;
        Ok(workspace.candidate == word)
    }
}
