# ZAFF reconstruction from independent internal displacements

## Scientific definition

ZAFF is a chemically defined representation of the QM information available.
Geometry and library data provide ZAFF0. The existing harmonic routes provide
ZAFF1/ZAFF2 in the same permanent generalized inverse-power family initialized by
the ZAFF0 library prior. ZAFF3 adds the higher local derivatives actually measured and the
scan information needed by large-amplitude motions. Missing derivatives are
not interpreted as measured zeros.

The acquisition coordinates are nonredundant ESALC-I. The representation of
the PES remains a redundant set of physical ZAFF primitives. Both local
chemical symmetry and the existing ORACLE typing/periodicities are retained
through the definitions supplied by the established tools.

1. SMITH realizes reference and ± displacements in its frozen internal basis
   with a consistent Eckart frame. Redundant field primitives are not varied
   as independent acquisition coordinates.
2. LINK supplies full-precision Cartesian QM Hessians. Every Hessian is
   symmetrized. The full preceding ZAFF Hessian, including Gaussian
   electrostatics and vdW, is subtracted once at the same geometry.
3. ARCHITECT differences these residual Hessians and the analytic Hessians
   of unit native corrections on the same realizable geometries. Solving the
   resulting linear constraints maps the acquired derivatives into the
   primitive representation. The analytic columns include native-coordinate
   nonlinearities, switches and the gradient-times-B-prime chain rule.
   This avoids assigning an arbitrary inverse to a redundant primitive tensor.
4. The rank-revealing solve chooses the minimum scaled coefficient norm in
   unresolved redundant directions. Scales are explicit priors. Derivatives
   absent from the stencil are not added as zero equations. The result only
   certifies reconstruction of the observed local information.
5. Small whole terms may be removed under an explicit cumulative bound on
   their contribution to the normalized derivative equations. This preserves
   each term's periodicity and dissociation behaviour. The total residual
   is checked again after truncation.
6. The frozen native PES supplies Cartesian E/G/H to TRINITY. Normal modes,
   finite differences and anharmonic spectroscopy are computed from that PES.
   No QM anharmonic frequencies enter its construction.

## Reference functions

Let x = r-r*, u = r*²(1/r* − 1/r), and f_n denote the component's acquired
local derivatives. A polynomial P4(u) is determined by matching orders 0–4:

    a0 = f0
    a1 = f1
    a2 = f2/2 + f1/r*
    a3 = f3/6 + f2/r* + f1/r*²
    a4 = f4/24 + f3/(2r*) + 3f2/(2r*²) + f1/r*³

A local-derivative-preserving radial completion is

    V(r) = De + exp[-(alpha_library x)^6] [P4(u) − De].

It retains derivatives through fourth order and tends to the library
component's dissociation energy with zero force and curvature. Energy uses
the same zero as the library component; the reference geometry need not be
the minimum of that component. The sixth-order switch is used here because
it leaves all four matched derivatives unchanged. This local reconstruction
must still be checked against scans: asymptotic correctness does not prove
absence of intermediate spurious wells. Short-range compression outside the
fit domain also requires validation.

For valence angles, P4(cos(theta) − cos(theta*)) is determined by the same
local derivative constraints. Linear angles use the established linear-bend
coordinates rather than a singular cosine inversion. The field applies its
bond-support switches to angular terms.

For a torsion with chemically assigned periodicity p, set t = p(phi−phi*):

    V(phi) = f0 + b sin(t) + c [1−cos(t)]
             + d sin(t)[1−cos(t)] + e [1−cos(t)]²
    b = f1/p
    c = f2/p²
    d = (f3/p³ + b)/3
    e = (f4/p⁴ + c)/6.

This is an ordinary Fourier potential of period 2pi/p matching orders 0–4.
Its coefficients are compiled into existing ZAFF absolute-angle Fourier
records. The chemical period is an explicit typing input, never inferred
from the molecule's name or adjusted to reproduce a barrier. A scan is still
needed to establish the global shape for LAMs; local derivatives alone do
not determine additional higher Fourier components.

Angular and mixed native terms carry all defining-bond switches. Truncation
removes entire terms, so the separated-fragment limit does not depend on
cancellation among retained and discarded coefficients. Electrostatic and
vdW interactions remain part of the total field after reconstruction.

## Code interface

- `compile_native_reference_parameter` creates standard ZAFF parameter
  records from the five local derivatives and explicit library/typing inputs.
- `acquire_esalci_hessian_stencil` consumes a nonredundant SMITH coordinate
  provider and QM/full-ZAFF Hessian callbacks in Eh/angstrom². Callbacks can
  read saved results or use authorized LINK calculations.
- `reconstruct_native_from_esalci_hessians` reconstructs native corrections
  with zero central energy, gradient and Hessian. Its rank, truncation bound
  and residuals are returned explicitly.
- `reconstructed_zaff_evaluator` composes the frozen correction with the full
  baseline and returns TRINITY-compatible Cartesian derivatives in atomic
  units. It does not manufacture dipole derivatives or other properties.

This is a programmatic reconstruction path. It does not change an immutable
KeyMaker protocol or its default settings. The present rank solve has a
memory guard and accepts a bounded candidate block; automatic partitioning
of large candidate catalogs is not supplied by this API.

## Validation and molecular status

The numerical tests use independent automatic differentiation of an explicit
molecular-coordinate potential. They cover SMITH displacement realization,
redundant primitive recovery, prediction at a geometry excluded from the
stencil, reference constraints, derivative units, periodic branch continuity,
chemical periodicity, dissociation, and bounded truncation. They also verify
reference functions through derivative order four and standard ZAFF record
evaluation.

These tests validate the implementation. They do not certify a new glycine
fit. The rejected E/G-only glycine candidate is not relabelled as the result
of this Hessian-based reconstruction, and no new QM jobs are launched by
these tests or by installing the API.
