# Prescribed HDC poles: general positive self-energy family and missing selection

## Conclusion and scope

A general positive realization with prescribed pole energies can be written
explicitly. It is a *family parameterized by residues*, not a unique physical
HDCPT2 property completion. This construction does not solve the problem of
selecting residues from the mechanical field without a spectral/variational
calculation. Nonuniqueness does not prohibit proposing a new approximation;
it prohibits claiming that the approximation follows uniquely from the scalar
energy formula and second-order constraints. No physically selected new
approximation has been obtained here.

## 1. General reduced resolvent with prescribed visible poles

Let epsilon_a be the prescribed real HDC energies visible in a fixed P space.
Choose nonzero Hermitian positive residues W_a with sum_a W_a=I_P. Define

    G_H(z)=sum_a W_a/(z−epsilon_a),
    Sigma_H(z)=z I_P−A−[G_H(z)]^−1.

This is an explicit closed expression for the self-energy family. It imposes
the desired poles of G_H exactly; it does not determine the weights W_a.
The inverse is defined off poles and zeros of G_H. A zero of the reduced
resolvent can be an eliminated-space pole, not a physical singularity of the
full parent resolvent.

Every such positive family has a self-adjoint realization. Take the auxiliary
space direct sum of the residue ranges and an isometry V with components
W_a^1/2, so V†V=I. Let E=direct_sum_a epsilon_a I on that space. Then

    V† (zI−E)^−1 V = G_H(z).

Complete the isometry to a unitary [V,V_Q]. In this coordinate representation,
E has Hermitian blocks A_H=V†EV, B_H=V_Q†EV, D_H=V_Q†EV_Q. The Schur complement
gives Sigma_H=B_H†(z−D_H)^−1 B_H when A=A_H. The realization has dimension
sum_a rank(W_a); simple full-space levels require rank-one residues for every
visible pole. Different choices of the complementary embedding correspond to
basis freedom in the eliminated space. They do not specify physical property
matrices there.

## 2. Moment constraints and physical information

Write M_k=sum_a epsilon_a^k W_a. Expanding at large z gives

    G_H(z)=I/z + M1/z² + M2/z³ + ...,
    Sigma_H(z)=(M1−A)+(M2−M1²)/z+O(z^−2).

To retain a given P block and coupling Gram moment, require

    M1=A,
    M2=A²+B†B.

These are necessary constraints, not a universal unique residue prescription.
A full mechanical parent supplies further moments and embedding information;
requiring all of them fixes its own physical spectrum and cannot in general
retain a different prescribed HDC spectrum. Any effective completion that
changes that spectrum changes some higher-order/moment data.

## 3. Metric and vertex compatibility

The common two-energy normalization kernel is

    N_H(z,w)=I−[Sigma_H(z)−Sigma_H(w)]/(z−w)
            = G_H(z)^−1 [sum_a W_a/((z−epsilon_a)(w−epsilon_a))] G_H(w)^−1.

The order of noncommuting factors is retained. The equal-energy limit uses a
derivative, not a gap cutoff. An explicit self-adjoint realization generates
all property vertices by the previously derived common lift. Knowing W_a
alone, however, does not specify the embedding of arbitrary physical O into
that parent space. Nor does it specify how W_a depends on an external field.
Both matter for mechanical and electrical anharmonic transition amplitudes.

## 4. Explicit positive nonuniqueness with the same low moments

Take four poles epsilon=(-3,−1,2,5) and scalar weights

    w^(1)=(0.295, 0.150, 0.330, 0.225),
    w^(2)=(0.205, 0.350, 0.170, 0.275).

Both are strictly positive and give

    M0=1, M1=0.75, M2=9.75,
    B†B=M2−M1²=9.1875.

They therefore have identical visible energies, the same P block and the same
coupling norm, but different spectral weights and self-energies. For an
external initial state connected only to the P reference, those weights are
directly its normalized line strengths. At z=0.4+0.7i the two self-energies are
1.894751−5.476920i and −3.274517−3.540007i. Both are reconstructed from explicit
Hermitian realizations to less than 4e−15. This example does not hold the full
eliminated block fixed; that additional physical requirement must not be
confused with merely fixing energies and low moments.

## 5. Second-order agreement also leaves higher-order freedom

Let U(lambda) be any common unitary completion with prescribed energies E(lambda)
and the desired mechanical expansion through lambda². For an anti-Hermitian
T respecting the declared symmetry, define

    U_T(lambda)=exp(lambda³ T) U(lambda),
    H_T=U_T E U_T†.

All prescribed energies are unchanged. H_T−H=O(lambda³), and property matrices
also agree through second order, but finite-coupling probabilities generally
differ. The projector residues remain positive, orthogonal and complete.
Thus energies, unitarity, symmetry and second-order perturbative matching do
not by themselves select a unique all-orders property completion.

The archived example uses a three-state real unitary, with no spectral solve.
Halving lambda gives Hamiltonian-difference ratios 8.00019 and 8.00005,
confirming the cubic order. At lambda=1, one source strength vector changes
from (0.960563,0.039338,0.000099) to (0.663444,0.011599,0.324957), with the same
energies. This shows model freedom, not an acceptable physical alternative or
an error bar for HDCPT2.

## 6. Exact boundary of the completed derivation

The explicit self-energy family, its existence by positive realization, moment
constraints and compatible metric are derived. A unique or physically justified
selection of W_a and of the property embedding from the mechanical field has
NOT been derived. This is exactly the remaining HDC operator-closure problem.
A variational/spectral calculation would select mechanical functions but is
not the requested direct extension. Choosing an arbitrary member of this
family would introduce another unvalidated model, not finish the derivation.

Therefore the requested physical derivation remains incomplete. The result
is a precise parameterization of what is undetermined, not a working direct
HDCPT2 method. No production solver or main-manuscript scientific claim is
changed by this note.

## Reproduction and literature context

`verify_family.py` and `report.json` archive the calculations and source hash.
The exact projection/realization identities are established spectral theory.
Yang and Bloino, Front. Astron. Space Sci. 8, 665232 (2021), sections 2.2–2.3,
explicitly discuss the missing effective Hamiltonian and the difficulty of
extending DCPT2/HDCPT2 energy transformations to transition moments:
https://doi.org/10.3389/fspas.2021.665232 . This contextual observation is not a
proof that no new approximate completion can be developed.
