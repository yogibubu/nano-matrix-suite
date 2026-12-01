# Collective two-energy kernel: self-energy, metric and every property

## Status and scope

The derivation below closes the exact common kernel for a specified Hermitian
parent operator. It is the Feshbach/Schur projection construction, not a new
HDCPT2 approximation. It supplies the joint equations that a proposed HDC
operator completion must obey. Its self-energy is exact; replacing physical
energies by prescribed HDC numbers is not justified unless the new self-energy
has those poles. No scalar HDC closure is claimed.

## 1. Eliminate partners collectively

Use a fixed orthogonal P/Q partition,

    H = [[A,B†],[B,D]],   Q_z=(zI−D)^−1.

Solving the Q row of (zI−H)R=I and substituting into the P row gives

    Sigma(z)=B† Q_z B,
    G(z)=[zI−A−Sigma(z)]^−1.

Define Omega(z)=[I; Q_z B] and its analytic left partner
barOmega(z)=[I, B†Q_z]=Omega(z*)†. Then

    R(z) = [[0,0],[0,Q_z]] + Omega(z) G(z) barOmega(z).

This is a common resolvent for all references and couplings. The eliminated
block D includes interactions among partner states. In occupation notation,

    Sigma_nm(z)=sum_pq B_pn* (Q_z)_pq B_qm.

Expanding Q_z in its off-diagonal couplings retains shared intermediate paths,
including reference→partner1→partner2 when the direct reference→partner2
matrix element is zero. These are operator-valued coefficients, not independent
pair shifts. No distinction between positive and negative harmonic gaps is used.

## 2. Derive the two-energy property kernel

For any full property O (scalar, vector or tensor component), block multiplication
gives the exact projected response identity

    P R(z) O R(w) P = G(z) Gamma_O(z,w) G(w),

where

    Gamma_O(z,w) = O_PP + O_PQ Q_w B + B† Q_z O_QP
                    + B† Q_z O_QQ Q_w B
                 = barOmega(z) O Omega(w).

This is the requested collective property kernel for the given parent operator.
It treats every supplied electrical derivative with the same mechanical lift;
it does not invent missing derivatives. Complex phases and interference are
retained before any modulus is squared. The left leg uses z, not z*, in the
analytic formula; the physical real-energy matrix element uses both real poles.

An equivalent derivation adds a field eta O to the parent H. Since
 delta Q_z=Q_z (delta D) Q_z, one obtains at equal energies

    Gamma_O(z,z) = d/deta [A(eta)+Sigma(z;eta)] at eta=0.

Therefore a change in the self-energy prescription must be differentiated
consistently when deriving property vertices. Applying a mechanical denominator
filter and leaving independent electrical/normalization factors unchanged does
not follow this construction.

## 3. The normalization and two-energy divided difference

For O=I,

    N(z,w)=Gamma_I(z,w)=I+B† Q_z Q_w B.

The resolvent identity of the partner block gives

    Sigma(z)−Sigma(w)=(w−z) B† Q_z Q_w B,

and therefore

    N(z,w)=I−[Sigma(z)−Sigma(w)]/(z−w).
    N(E,E)=I−Sigma'(E),   Sigma'(E)=−B† Q_E² B.

The implementation evaluates the product form directly, including z=w, rather
than dividing a cancellation-prone difference. For real E away from a partner
pole, N(E,E) is positive definite. For complex contour arguments N(z,w) is an
analytic metric kernel, not a positive Hilbert norm.

Suppose E_a is a simple physical pole and

    [E_a I−A−Sigma(E_a)] u_a=0.

The full function is Psi_a=Omega(E_a)u_a. Its normalization is
 u_a†N(E_a,E_a)u_a=1. Subtracting the reduced equations at two different poles
gives u_b†N(E_b,E_a)u_a=0, without independently orthogonalizing those functions.
For every property,

    <Psi_b|O|Psi_a> = u_b† Gamma_O(E_b,E_a) u_a.

Thus mechanical self-energy, orthogonality, normalization and all property
vertices arise from one operator. The two-energy metric is the collective
replacement for inconsistent products of isolated gap filters.

## 4. Projectors, continuity and avoided crossings

Full projectors are residues or contour integrals of the same R(z). Physical
branches may exchange bare character. Cluster projectors remain the relevant
objects at an exact internal degeneracy, provided the cluster stays isolated.
No arbitrary resonance membership is inferred from a gap threshold.

Q_z can have an eliminated-block pole even when the full R(z) is regular.
This is a partition-chart singularity. Complex contours or a different
partition avoid evaluating that artificial intermediate pole; no denominator
snapping is permitted. The full formula reconstructs the common resolvent.

Computing poles/residues of G remains a spectral calculation. Linear solves
instead of an eigensolver do not turn this exact construction into a direct
occupation-polynomial HDCPT2 closure. The implementation intentionally returns
kernel functions, not claimed HDC eigenvectors or transition lines.

## 5. Precise condition on an HDC extension

A proposed Sigma_HDC(z;eta) must specify one common operator completion and its
field dependence, not just scalar energy shifts. It must supply:

* physical admissibility of its poles and residues;
* N_HDC(z,w)=I−[Sigma_HDC(z)−Sigma_HDC(w)]/(z−w);
* the property vertex obtained from the same field-dependent completion;
* consistency of prescribed energies with its pole equation;
* the collective weak-coupling coefficients and branch continuation.

The metric identity alone is necessary, not sufficient, for positive complete
full-space projectors. An explicit self-adjoint parent realization supplies
sufficient compatibility in the exact construction above. General causal
energy-dependent self-energies need their auxiliary-state/metric realization
specified rather than assuming that reduced residues are orthogonal projectors.

The published scalar HDCPT2 energies do not determine Sigma_HDC or its field
functional derivative. This remaining model derivation has not been obtained
here. The present result is an exact, compatible collective kernel and a
verified implementation on which a proposed HDC completion can be tested;
it is not that completed approximation.

## 6. Implementation and numerical checks

`matrix_trinity.collective_kernel.CollectiveResolventKernel` implements Q_z,
Sigma, Sigma', G, Omega, N, arbitrary-component Gamma_O, the projected double
resolvent and full R reconstruction. It performs only matrix multiplications
and linear solves and has an explicit workspace budget. No production solver
or energy model is modified.

Nine focused tests pass, covering:

* 2-, 3- and 5-state reconstruction against a full independent inverse;
* the two-energy divided difference, equal-energy derivative and identity vertex;
* complex stacked tensor properties and adjoint covariance;
* finite-field differentiation of the parent kernel;
* physical-pole normalization, orthogonality and transition amplitudes against
  independent exact three-state eigenvectors used only as references;
* an indirect shared-partner path with zero direct coupling;
* unitary basis covariance and allocation guards.

The tests verify exact-kernel algebra, not a new HDCPT2 approximation.
Run `python -m pytest tests/test_matrix_trinity_collective_kernel.py -q` in the
source checkout environment. Archived JUnit results and source hashes identify
the actual run.

## Primary source

H. Feshbach, “A unified theory of nuclear reactions. II,” Ann. Phys. 19,
287–313 (1962), https://doi.org/10.1016/0003-4916(62)90221-X .
The projection construction and resolvent identities are established theory;
no novelty is claimed for them. The unresolved research objective remains a
direct HDCPT2-compatible occupation-dependent operator completion.

## Prescribed-pole completion analysis

`HDC_PRESCRIBED_POLE_COMPLETION.md` derives the explicit positive self-energy
family for prescribed energies. It identifies residue matrices and physical
property embeddings as undetermined data, including after second-order matching.
No physically selected HDC property closure has been derived.
