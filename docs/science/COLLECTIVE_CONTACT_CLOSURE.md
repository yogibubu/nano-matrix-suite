# Symmetric collective contact closure

Status: research candidate rejected by the independent two-state physical
qualification. All 14 focused algebraic/continuity regression cases pass, but
stationary mixing and borrowed strengths have unacceptable errors. Existing
production solvers are not changed. This replaces the lower-bright Gram prescription as
the candidate closure; its formulas and counterexample remain for provenance.

## Fixed reference, not spectral ordering

Inputs are a fixed oriented P/Q partition and H=[[A,B†],[B,D]]. The orientation
is reference information and is held fixed across a continuation; it is not a
resonance-selected polyad. The prescription is covariant under independent
unitary changes inside P and Q, but is not claimed invariant under replacing
the partition or exchanging its orientation. Energies alone do not determine
this additional choice.

On Hilbert–Schmidt coherence space define

    L(Y) = DY − YA
    M(Y) = (BB†Y + YB†B)/2
    K = L² + 4M
    F = (L K^−1 + K^−1 L)/2 + 8 K^−3/4 M K^−3/4
    X = −F(B).

All products retain their indicated order. F is a Hermitian superoperator with
an odd dispersive term and a positive even resonant term. This is an explicit
interpolation assumption, not a consequence of scalar HDCPT2. The even sandwich
retains phases and shared-state paths. Its coefficient 8 enforces X=−polar(B)
at a common zero gap, since K=4M then gives F=M^−1/2. No width or molecular
parameter is fitted. The interpolation profile is not uniquely fixed by these
endpoint constraints.

For any finite X, C=(I+X†X)^−1/2, Fq=(I+XX†)^−1/2 and
U=[[C,−X†Fq],[XC,Fq]] give one common unitary. Every property, including all
supplied electrical derivatives, uses U†OU. Supplied HDC occupation-polynomial
energies remain separate. U diag(E_HDC) U† defines the corresponding completed
energy model, not the unchanged physical H.

## Perturbative and resonant limits

For B=λB1+λ²B2 and invertible L=L0+λL1, **with either sign or interleaving**,
M=O(λ²), K^−1=L^−2+O(λ²). Therefore

    X = −L^−1 B + O(λ³)
    X1 = −L0^−1 B1
    X2 = −L0^−1(B2 + L1 X1).

This recovers block perturbation theory through order two without selecting
negative-gap branches. Internal block dynamics still belongs to A and D.
For a common exact resonance L=0, functional calculus on B f(B†B) gives
M^−1/2 B=polar(B) on the bright channels. Thus X=−polar(B) and normalized
bright states have equal P/Q weights. The interpolation gives up exact DC
functions at *finite* common gap; it retains the two endpoint requirements.

In a scalar channel, g=|b|, the new graph is

    x = −b [d/(d²+4g²) + 8g²/(d²+4g²)^(3/2)].

At fixed nonzero d, x→0 as b→0 from any direction. It has no lower-branch swap.
At d=0, g>0, x=−b/g. The real signed-gap response can be nonmonotonic and can
have a cancellation on the negative-gap side. For example x=0 at
 d/g=−sqrt(−2+sqrt(68)). This is a feature to qualify against reference mixing,
not an exact physical eigenstate prediction or an intensity error bound.

## Global regularity theorem and physical degeneracies

K≥0 for arbitrary Hermitian A,D. Its kernel is exactly ker L ∩ ker M.
If Y is a nonzero kernel element, then

    DY=YA, B†Y=0, YB†=0.

Decompose Y into its common-energy components
Y_E=P_D(E)Y P_A(E). At least one Y_E is nonzero. Its range lies in the E
 eigenspace of D and ker B†; the range of Y_E† lies in the E eigenspace of A
and ker B. Thus H has two independent eigenvectors (p,0) and (0,q) with the
same energy E. Conversely any such cross-block pair of dark equal-energy
vectors supplies a kernel element Y=qp†.

Consequently **a nondegenerate physical H always has K>0**, for any fixed
partition. K may also remain positive at many physical degeneracies. On the
entire domain K>0, all powers, X, U and transformed properties are smooth.
Artificial singularities caused by L+sqrt(L²+4M) are eliminated. On any compact
path with min eig(K)>0 uniformly, the map and its derivatives are bounded.
The code reports the scaled minimum eigenvalue and condition estimate; small
numerical eigenvalues request precision/subspace data, not a resonance cutoff.

This does not define unique individual functions at genuine dark degeneracies.
There the continuous object is a specified complete subspace, handled by the
frame atlas and cluster-strength interface. A limiting frame/density is still
input: the code does not infer a preparation or invent individual branches.

## Previous counterexample and approximation error

For A=0, D=diag(−1,−2), and B→0 in any direction, L is invertible and K→L²>0.
The new graph tends to zero and the reference projector tends to P independently
of the approach. This analytically removes the earlier nondegenerate endpoint
failure. Unlike the Gram rule, the reference label is continued diabatically.

The Riccati residual E=B+DX−XA−XB†X is generally nonzero, including at finite
common gap. As before, (U†HU)QP=Fq E C and δ=||Fq E C||2 bounds the operator
change on deleting this transformed off-diagonal block. It is not an error bar
for an intensity or the separately prescribed HDC energies. No claim of physical
accuracy follows from continuity, normalization or perturbative consistency.

## Implementation and usage

```python
from matrix_trinity.collective_contact import collective_contact_graph

result = collective_contact_graph(A, D, B)
property_eff = result.transform_property(property_components)
frame = result.subspace(block="p", coordinate_id="common-occupation-basis")
```

The result reuses the existing normalization, generic property and frame APIs.
Only auxiliary coherence kernels are diagonalized to evaluate matrix functions;
there is no diagonalization of physical H and no eigenvector refinement.
Dimensionless scaling protects kernel construction against unit changes. An
explicit memory budget bounds the dense reference implementation. Independent numerical regression is complete, and the initial physical
qualification fails as detailed below. Automatic partition construction,
occupation-function realization and factorization of disconnected components
are not implemented for this rejected candidate. This is not yet a production replacement
for Wang–Landau/cascade calculations.

## Numerical qualification outcome

The isolated regression suite passes 14/14 cases. An independent 401-point
physical two-state scan fails: at d/|b|=-2.499242 the exact smaller transition
strength is 0.109612 while the interpolation gives less than 1e-30, and near
d/|b|=-1.40 the closest exact projector has squared overlap only 0.500274.
No relabeling of two eigenstates can remove the latter error. The equal-weight
resonance endpoint is reproduced, but intermediate-coupling physics is not.
The candidate is not recommended for production or physical claims.
Reproduce with `scripts/qualify_collective_contact.py --run-regression`.
