//! Coefficient and ordered systematic message maps.
use crate::{
    algebra,
    code::{GrsCode, ProjectivePoint},
    error::Error,
    syndrome::SyndromeDecoder,
};
use alloc::{sync::Arc, vec::Vec};
use fgf::{Elem, FieldBuffer};
use linear_code::code::{Code, Dimension, Encoder, Membership};
use poly_ring::{
    eval::{DomainScratch, EvaluationDomain, MultipointScratch, evaluate_multipoint_into},
    poly::Polynomial,
};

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
            Some(EvaluationDomain::arbitrary(points)?)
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
