# Neural residuals for capture surfaces

## Scope and ownership

`matrix_architect.neural_residual` fits a residual of a resident analytic PES
using retained energy and gradient records. ORACLE supplies chemical perception,
fragment identities and attachment domains; SMITH supplies coordinate maps and
symmetry operations. The new module accepts their descriptor derivatives and
does not reconstruct these data or acquire electronic points.

Install the optional `matrix-architect[neural-residual]` dependency. Numerical
fitting and benchmarks run on the designated compute host.

## Reference and asymptotic preservation

For bounded native descriptors z, the supplied reference-map descriptors z_ref,
and a smooth envelope w, the additive correction is

    delta V = w [N(z) - N(z_ref)].

The complete derivative includes both descriptor maps and the envelope. Along
the reference path, the correction and its tangential derivative vanish. A
bounded neural function with an envelope decaying faster than the retained
analytic long-range terms leaves their coefficients unchanged. The model uses
symmetry averages of network outputs, with a normalization that commutes with
the supplied permutation group.

For signed analytic components A_c (for example positive repulsion and negative
dispersion), a shared network can provide separate outputs. The interface supplies

    g_c = w [N_c(z) - N_c(z_ref)],
    ell_c = B tanh(g_c/B),
    delta V = sum_c A_c [exp(ell_c) - 1].

The multiplier is strictly positive and bounded between exp(-B) and exp(B).
It preserves the component's sign, the reference path, and a divergent
repulsive core. If g tends to zero at separation, the original asymptotic
coefficient is preserved. These properties do not prove the absence of
additional stationary points at finite separation.

A single shared PES can be sampled over disjoint attachment domains. Separate
networks on adjacent domains require explicit matching of boundary values and
derivatives; domain ownership alone does not establish continuity.

## Fitting and evaluation

The caller provides energy and directional-gradient residuals after subtraction
of the fixed analytic field. The training indices determine all normalization
and optimization. A separately calibrated radial component is frozen before
fitting the angular correction. Calibration observations are not independent
validation data.

Energy and force expressions use explicit one-hidden-layer formulas. The
optional Levenberg–Marquardt solver uses an exact parameter Jacobian, checked
against an independent finite parameter displacement. Adam can supply an
initial estimate. Existing model records can be resumed with identical
architecture, normalization, units and symmetry.

Models serialize finite weights and normalization to JSON without executable
object loading. The record remains unqualified until the complete potential
passes its energy/force checks, reference-curve checks, symmetry and physical
shape checks. Excluded configurations do not enter the loss. Repeated use of
their errors during method development must not be described as blind final
validation.

## Reference

S. Vari, C. de Falco, and C. Cavallotti, *NN-VRCTST: Neural Network Potentials
Meet Variable Reaction Coordinate Transition State Theory for the Rate Constant
Determination of Barrierless Reactions*, J. Chem. Theory Comput. **21**,
10373–10384 (2025), https://doi.org/10.1021/acs.jctc.5c01288.
Their physics-inspired neural representation motivates the use of a structured
neural PES here. The reference subtraction and multiplicative residual above
are the interfaces implemented in this module, rather than a reproduction of
that article's architecture.

Component observations have shape (configurations, energy-plus-directions,
components). A shared hidden layer couples their learned angular descriptors;
the exponentials preserve each component sign separately.
