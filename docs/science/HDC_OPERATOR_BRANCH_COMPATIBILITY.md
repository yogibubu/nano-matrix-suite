# Operator closure: branch compatibility and perturbative conditions

Status: derived constraints and verified exact small-system references. No new
HDCPT2 closure or production solver is claimed here. The failed interpolations
are not repaired or renamed. This analysis explains their failure before any
additional interpolation is considered.

## 1. A fixed bare label is incompatible with uniformly accurate stationary mixing

Consider H(d)=[[0,g],[g,d]], with real g>0 and d ranging over the real axis.
Let Pi_−(d), Pi_+(d) be the exact lower and upper projectors. They are continuous
for every finite d, and tend to different bare projectors on opposite wings.
Let C(d) be any continuous rank-one approximate projector that tends to the
*same* bare P projector for d→−infinity and d→+infinity. This is the assumption
made by the rejected fixed-reference contact interpolation.

Define f(d)=Tr[C(d)(Pi_−(d)−Pi_+(d))]. The limits of f are −1 and +1,
respectively. The intermediate value theorem gives a point d* with f(d*)=0.
Since Pi_−+Pi_+=I and Tr C=1, both overlaps at this point equal 1/2.
Therefore no such construction can maintain squared overlap >1/2 with some
physical eigenstate everywhere. The poor fidelity is not merely a bad choice
of rational interpolation coefficients.

This theorem assumes continuity and the stated same-bare-label asymptotes.
It does NOT assert that physical projectors fail to be continuous through an
avoided crossing: each physical branch is continuous and exchanges bare
character. Nor does it invalidate HDCPT2 scalar energies. It identifies an
incompatible requirement imposed on the proposed wavefunctions. Restoring
accuracy requires permitting the physical branch to exchange its occupation
character and treating labels as reference information, not as a global gauge.

For the rejected contact formula, a direct numerical root gives
 d*/g = −1.399521032495684, with fidelities 0.5000000000000000 and
0.4999999999999997. A change of chart or column phase cannot change them.

## 2. The correct objects for phase-independent probabilities

For a common Hermitian operator, use projectors satisfying

    Pi_a†=Pi_a,
    Pi_a Pi_b=delta_ab Pi_a,
    sum_a Pi_a=I.

The transition strength for a rank-one initial state is

    S_ab(O)=Tr[Pi_b O Pi_a O†].

For an initial density rho_a supported in the initial cluster, replace Pi_a
by rho_a. Without that density, a higher-rank Pi_a gives a sum over initial
states, not a thermal or degeneracy average. At true degeneracies, complete
cluster projectors and appropriately transformed densities are the meaningful
objects; individual branches need continuation data. Energy or state-character
labels may exchange without changing the unlabeled physical spectral measure.

These projector and trace identities are established spectral-operator algebra,
not the new HDCPT2 extension. They supply its necessary acceptance conditions.

## 3. Derivation from the perturbative equation

For H(lambda)=H0+lambda V+lambda² W define R(z)=(zI−H)^−1 and R0=(zI−H0)^−1.
Its perturbative expansion is

    R = R0 + lambda R0 V R0
        + lambda²(R0 W R0 + R0 V R0 V R0) + O(lambda³).

For a contour enclosing the chosen isolated level or complete cluster,
Pi=(2 pi i)^−1 integral R(z) dz. Thus the first- and second-order projector
coefficients follow from this *common* expansion. Shared paths are contained
in R0 V R0 V R0, rather than independent pair corrections. Idempotency fixes
normalization terms and collective orthogonality:

    (Pi0)²=Pi0,
    Pi0 Pi1 + Pi1 Pi0 = Pi1,
    Pi0 Pi2 + Pi2 Pi0 + (Pi1)² = Pi2.

The common resolvent identity

    R(z)−R(w) = (w−z) R(z) R(w)

and R(z)†=R(z*) impose compatibility across energies and operators. A scalar
replacement in each energy denominator does not in general preserve that
identity, so bounded pair amplitudes cannot by themselves establish common
orthogonal wavefunctions. The regularization must specify a compatible common
operator/resolvent, not only finite denominators. Merely restating the resolvent
is not a solution: evaluating it exactly still contains the spectral problem.

## 4. Exact references used for the two/three-state check

For two states let c=Tr(H)/2 and r²=Tr[(H−cI)²]/2. Then

    e_±=c±r, Pi_±=[I±(H−cI)/r]/2.

For a nondegenerate three-state H, the roots e_i of its characteristic cubic
are found from trace/determinant invariants, and

    Pi_i = product_(j!=i) (H−e_j I)/(e_i−e_j).

These common matrix polynomials include all coupling pathways. They do not
construct physical eigenvectors, but they DO evaluate an exact spectral
problem and are not a scalable algebraic occupation/HDCPT2 solution. Exact
repeated roots require complete cluster treatment, not a denominator cutoff.
The reference script only uses simple-spectrum examples.

An independent 402-case comparison against numpy.linalg.eigh gives maximum
energy error 4.44e−15, projector norm error 2.68e−15 and strength error 3.38e−14.
It includes complex couplings and multiple avoided crossings. This validates
the reference formulas, not a newly proposed HDC approximation.

For H0=diag(0,2,5), V01=0.4, V12=0.3 and V02=0, the second-order reference
component on state 2 is

    c2^(2)=V21 V10/[(E0−E2)(E0−E1)]=0.012.

The exact lowest projector component Pi_20/lambda² is 0.01199989560 at
lambda=0.01. This gives a concrete signed shared-path constraint that any
regularized common operator must recover outside resonance.

## 5. Remaining scientific problem

Specifying HDC energies E_a gives a candidate resolvent

    R_HDC(z)=sum_a Pi_a/(z−E_a),

but does not specify its residues Pi_a. Conversely, taking exact residues from
a separately solved mechanical Hamiltonian is the spectral/variational route
already excluded as the claimed direct extension. Using the polynomial
references above does not evade that distinction.

The unresolved derivation is a common regularized operator or equivalent
residue equation that determines these projectors, retains shared-path
perturbation coefficients, and allows physical branch exchanges. The scalar
HDC prescription and finite-denominator interpolation alone do not determine
it. No such new equation has been derived or numerically qualified in this
step. These necessary conditions narrow the problem; they do not close it.

## Reproduction and sources

Run `python scripts/verify_operator_closure_compatibility.py --output report.json`.
No production solver, existing energy prescription or molecular calculation is
modified. Primary mathematical background: Kato, *Perturbation Theory for Linear
Operators*, chapter II, sections 1 and 6 (spectral projections and analytic
continuation), https://www.maths.ed.ac.uk/~v1ranick/papers/kato1.pdf ;
Bravyi, DiVincenzo and Loss, Ann. Phys. 326, 2793 (2011),
https://arxiv.org/abs/1105.0675 (common unitary/direct-rotation framework).


## 6. Three-state compatibility excludes a simple gap-only denominator fix

The preceding common-resolvent expansion gives an explicit projector formula.
For P=|a><a| and R_a=sum_(j!=a) |j><j|/(e_a−e_j),

    Pi1 = P V R_a + R_a V P,
    Pi2 = P V R_a V R_a + R_a V P V R_a + R_a V R_a V P
          − P V P V R_a² − P V R_a² V P − R_a² V P V P,

with the first-order expression for W added to Pi2 when H includes lambda² W.
The repeated-pole residues give the three minus signs; they are normalization
and energy-feedback terms, not optional corrections.

Now replace 1/d by a real odd f(d), while retaining these otherwise unchanged
RS formulas. A three-state chain with V01,V12 nonzero and V02=0 already suffices.
Set x=e0−e1 and y=e1−e2. The coefficient of V21 V10 in
sum_a (Pi_a^(2))_20 vanishes only if

    f(x+y)[f(x)+f(y)] = f(x)f(y).

For a continuous nonzero f on positive gaps, h=1/f is additive:
 h(x+y)=h(x)+h(y). Continuity gives h(x)=c x; hence f(x)=1/(c x).
The correct reciprocal-gap calibration fixes c=1. The solution is unbounded
at zero. An asymptotically reciprocal nontrivial f cannot escape by vanishing
at some positive x: choosing sufficiently large y in the functional identity
would contradict its nonzero asymptotic behavior. The identically zero filter
is excluded by perturbative calibration and by its absence of physical mixing.

This is a restricted no-go result: **bounded gap-only substitution in unchanged
RS projector formulas cannot preserve collective second-order completeness and
orthogonality for all three-state systems**. It does not exclude a coupling-
dependent collective HDC construction, changes of the perturbative kernel,
or a common unitary construction. Those require additional equations and do
not follow from the scalar replacement alone.

An explicit numerical audit uses e=(0,2,5), V01=0.4, V12=0.3 and V02=0.
The reciprocal reference gives second-order completeness defect 6.49e−18 and
orthogonality defect 7.76e−18. With f(d)=d/(d²+1), the same defects are
0.0024803130 and 0.0017538462. These are coefficient defects at second order,
not a high-order truncation error. The script
`scripts/verify_collective_residue_constraints.py` reproduces the audit.

## 7. What has and has not been obtained

The verified advance is an explicit three-channel compatibility condition that
the regularized residues must satisfy, in addition to branch continuation.
It rules out another class of denominator-only proposals before molecular
calculations. It does not supply a new collective residue equation.
No scientifically justified general direct HDCPT2 projector closure has been
derived in these steps. The derivation remains unresolved; no substitute is
introduced as a completed method.
