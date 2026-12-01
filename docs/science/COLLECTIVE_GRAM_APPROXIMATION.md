# Collective Gram square-root approximation

Status: historical candidate and dense reference implementation. Its singular
endpoint failure motivates the replacement in `COLLECTIVE_CONTACT_CLOSURE.md`.
No numerical or molecular qualification has been performed for this new model.
The implementation is isolated in `matrix_trinity.collective_gram`; existing
production defaults are unchanged.

## Definition and domain

Write H = [[A,B†],[B,D]] and L(Y) = DY − YA on P→Q operators, with the
Hilbert–Schmidt inner product. L is Hermitian and may have either sign:
no P/Q spectral ordering is required. No interaction is classified by an energy
window or a resonance threshold. The regular continuity domain is T=L+R>0.

Define M(Y) = (BB†Y + YB†B)/2, a positive Gram superoperator, and

    R = (L² + 4 M)^(1/2)
    X = −2 (L + R)^+ B.

The square root and inverse act on the complete coherence space, not separately
on matrix entries. The plus is the inverse on the range. Kernel directions have
zero source: M(Y)=0 implies B†Y=0 and YB†=0, hence <Y,B>=0.
For arbitrary Hermitian L, R≥|L|, hence T=L+R≥L+|L|≥0. If TY=0,
RY=−LY, and equality of the squared norms implies <Y,M Y>=0. Therefore
MY=0 and <Y,B>=0: even in the interleaved case the source lies in range T.
Full rectangular rank of B implies M>0, hence T>0. This is sufficient but
not necessary. On the entire open domain T>0, the formula is continuous, with
no energy-gap sign selection and no fitted width.

Numerical kernel decisions are made only at the reported floating-point
backward-error scale. Singular or unresolved charts are rejected by default.
Explicit `require_regular_chart=False` permits a pointwise range inverse but
reports that it has no continuity certificate. A range-inverse reset at a rank
change must never be called a continuous continuation.

The positive symmetrized Gram M is the new modeling choice. The scalar HDCPT2
energy prescription alone does not imply it. This construction supplies a
DC-inspired collective approximation for property functions alongside supplied
HDCPT2 energies; it does not reproduce the conventional scalar HDC hybrid at
arbitrary finite coupling.

## Derived properties

1. **Common-gap exactness.** For L=d I, M[B f(B†B)]=B(B†B)f(B†B).
   Consequently X=−2B[dI+sqrt(d²I+4B†B)]^+ is the exact lower-block DC
   graph. At d=0 every nonzero singular channel has X=−W, where B=W|B|;
   normalized bright functions have equal P/Q weights. Dark directions are zero.
2. **Weak-coupling limit.** For B=λB1+λ²B2 and L=L0+λL1 with L0>0,
   X=−L^−1 B+O(λ³). Thus X1=−L0^−1 B1 and
   X2=−L0^−1(B2+L1 X1). These are the block perturbation coefficients;
   resolving internal block dynamics is a separate input problem.
3. **Covariance.** Independent unitaries within P and Q conjugate L and M,
   so the graph transforms covariantly, including complex phases and degeneracies.
   This statement needs symmetry-invariant P/Q spaces; it does not construct them.
4. **Normalization and properties.** With C=(I+X†X)^−1/2 and
   F=(I+XX†)^−1/2, U=[[C,−X†F],[XC,F]] is unitary. Every property uses
   Oeff=U†OU, including all supplied electrical derivatives. Hermiticity,
   reciprocity and complete-space strength sums follow from this same U.
5. **Residual certificate.** E=B+DX−XA−XB†X and (U†HU)QP=FEC.
   Removing this last off-diagonal block changes H by spectral norm
   δ=||FEC||2. This bounds the resulting ordered eigenvalue shifts by δ.
   It is not an intensity error bar and does not bound differences from a
   separately supplied HDC energy polynomial.
6. **Interleaved continuity.** On T>0, matrix square root, inversion, graph
   normalization and U†OU are continuous for arbitrary signed gaps, including
   multiple simultaneous crossings. The domain needs neither distinct gaps nor
   a positive P/Q separation. On a compact path with min eig(T) bounded away
   from zero, the map is stable and smooth. The minimum denominator eigenvalue
   and condition estimate are reported. Singular endpoints have a separate
   status; see the obstruction below.

For arbitrary unequal gaps the Riccati residual is generally nonzero. It begins
at third order in the weak-coupling regime; it vanishes in the exact common-gap
case. These are mathematical statements, not numerical benchmark results.

## Energy and occupation interfaces

The routine deliberately returns no replacement energy spectrum. Given energies
E_HDC(n), U diag(E_HDC) U† defines an isospectral effective model whose property
matrix is U†OU. This is a model definition and does not identify the functions
with eigenvectors of the unchanged physical Hamiltonian. The residual above
compares to that physical block operator only.

The dense finite-domain implementation is a reference for future shift-operator
coefficient functions. It is not yet a common finite polynomial valid for all
occupations, nor is it wired into Wang–Landau production sampling. Disconnected
molecular components must use tensor-product transformations to preserve size
consistency; a global nonlinear block map does not guarantee that automatically.

## Usage

```python
from matrix_trinity.collective_gram import collective_gram_graph

result = collective_gram_graph(A, D, B)
property_eff = result.transform_property(property_components)
certificate = result.diagnostics["hamiltonian_defect_spectral"]
```

A and D are nonempty Hermitian arrays; B has shape (len(D),len(A)). All energies
and couplings use the same unit. Property arrays can have arbitrary leading
component axes with final shape (P+Q,P+Q). The code diagonalizes auxiliary
coherence kernels to evaluate matrix functions, not H to refine physical states.
Storage is quadratic in P×Q and work is cubic; a conservative allocation budget
rejects large dense calculations. No speed or scaling superiority is claimed.

## Branches and the exact-degeneracy obstruction

For one bright channel with d of either sign and nonzero b,

    x = −2b / (d + sqrt(d²+4|b|²)).

This is continuous through d=0 and follows the lower bright state. At fixed
negative d and b→0 its graph diverges while its normalized subspace approaches
Q. Consequently it cannot also retain the original P bare-state label in the
weak-coupling limit on that side. The perturbative coefficients above apply
to the identity-connected positive-gap branch. Interleaved branch labels must
follow the continued subspaces; conventional bare-label VPT2 on both sides is
not a property of this extension. No polynomial-energy labels are changed by
the routine, which returns no energies.

A universal continuous individual eigenbasis at every exact degeneracy is
impossible while retaining exact resonant mixing. For the two-state family
H(x,y)=x σz+y σx, the lower projector is

    P− = [I−(x σz+y σx)/sqrt(x²+y²)]/2.

Its limit at (0,0) depends on approach direction. This is a subspace obstruction,
not a removable sign convention. At that point only the full degenerate-space
projector has a unique limit. Strengths summed over a complete final cluster
Tr(Pi O† Pf O), with a specified initial projector/density, are invariant under
unitary frame changes within that cluster. Individual branches require a path
or additional physical information. The software raises at a singular chart
instead of inventing that information.

The regular interleaved extension and a frame-based chart atlas are implemented.
The atlas preserves supplied subspaces; it cannot repair a nonunique Gram-model
limit. Occupation-function realization and numerical qualification remain
separate tasks. A singular chart alone does not prove a physical degeneracy:
it can also mean the selected subspace has become orthogonal to the P chart.


## Implemented frame atlas and cluster observables

`matrix_trinity.collective_subspaces` represents a cluster by orthonormal
ambient columns C instead of requiring C's original P block to be invertible.
For any full-column-rank C there is a row subset J with C_J invertible. The
chart stores Z=C_rest C_J^−1 **and** C_J. Reconstruction exactly restores the
same columns, including their phases. Pivoted QR of C^T selects a replacement
chart when a preferred row subset is numerically singular. This changes
coordinates only: it does not recompute the Gram prescription in a new P/Q
partition, which would in general change the approximation.

`align_to(previous)` uses the polar factor of previous† current for a discrete
nearest-frame alignment. A nonsingular overlap is required; a singular overlap
requests intermediate path frames rather than inventing a polar factor. This
is not an exact finite-step Kato propagator. Cluster rank and membership are
supplied explicitly. Rotating a cluster requires transforming its reduced energy
matrix, properties and initial density by the returned basis change; retaining
only old diagonal energies would change the model.

Cluster strengths use ||C_f† O C_i||_F², or Tr(M rho_i M†) for a supplied initial
density. No degeneracy average, populations or photon factors are inferred.
The sum is invariant under internal frame changes, provided rho_i is transformed
consistently. These routines also accept externally supplied limiting frames;
they do not derive such limits when the Gram approximation lacks one.

```python
p_frame = result.subspace(block="p", coordinate_id="shared-mode-basis")
chart = p_frame.chart(preferred_rows=previous_chart.selected_rows)
same_frame = chart.to_frame()
transport = same_frame.align_to(previous_frame)
energy_in_new_frame = transport.transform_reduced_operator(reduced_energy)
strength = transport.frame.transition_strength(final_frame, dipole,
                                               initial_density=density_in_new_frame)
```

## New obstruction: a nonunique Gram limit without physical degeneracy

This is stronger than the exact-degeneracy caveat. Take P dimension one,
A=0 and D=diag(−1,−2). Approach B=0 along B=(epsilon,0)^T or
B=(0,epsilon)^T. For either nonzero epsilon, B has full rectangular rank and
the Gram map is regular. Each active scalar channel has

    x_j = −2 epsilon / (−a_j + sqrt(a_j²+4 epsilon²)),  a_j=1 or 2.

As epsilon→0, x_j ~ −a_j/epsilon. The normalized P column therefore tends
to Q_1 on the first path and Q_2 on the second. The endpoint physical
Hamiltonian is diag(0,−1,−2), with no degeneracy. Thus the fixed-branch Gram
prescription itself has no global extension to this point. Recharting,
rephasing or polar alignment cannot equate two different limiting projectors.

Consequently the completed chart machinery is not a universal completion of
the current Gram model. A globally defined model needs an additional branch
prescription or a different collective operator construction. Scalar HDCPT2
energies do not select it. The prototype continues to reject undefined Gram
endpoints, rather than returning path-independent intensities that do not exist
for the present formula. This counterexample is analytical; no numerical
regression has been performed for the new atlas.
