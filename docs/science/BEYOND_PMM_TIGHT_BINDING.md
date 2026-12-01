# Beyond polarizable atomistic models: differential tight binding

## Scope

This is a post-molecular-dynamics protocol. It is not ONIOM, does not run an
accurate calculation during dynamics, and does not introduce a polarizable
force field. CYPHER first clusters a completed solution trajectory. The
representative of every cluster is evaluated independently at the requested
accurate electronic-structure level. Resident MATRIX-GFN2/SF-TDA then
transfers only the fluctuation within that cluster.

The trajectory clustering is adaptive. CYPHER supplies the initial geometric
features, while the resident electronic layer qualifies each provisional
cluster against the error in the frame-minus-representative fluctuation. If
either the maximum or root-mean-square electronic residual exceeds its frozen
threshold, the cluster is bisected deterministically in electronic-descriptor
space and qualified again. Refinement stops only with certified children or an
explicit unqualified result at the declared depth/size limit; incomplete or
sampled coverage is never labelled a complete certificate.

For frame coordinates and environment `R,Q`, representative `R_k,Q_k`, and a
property `P`, the immutable protocol is

```
P_k(R,Q) = P_AI(R_k,Q_k) + P_TB(R,Q) - P_TB(R_k,Q_k).
```

For an energy and analytic nuclear gradient, the implemented conservative
first-order anchored form is

```
E_k(R,Q) = E_AI,k + g_AI,k . dR
           + E_TB(R,Q) - E_TB,k - g_TB,k . dR
g_k(R,Q) = g_AI,k + g_TB(R,Q) - g_TB,k.
```

The linear terms are mandatory: omitting them would make the reported energy
and gradient mutually inconsistent.

## Discrete/continuum environment

The electronic region contains the solute and a fixed set of nearby solvent
molecules. More distant solvent molecules retain the declared pure-solvent
charges, optionally augmented by the published ORACLE additive hydrogen-bond
model. The remaining environment is represented by the EPOC ellipsoidal
reaction field. Explicit-region membership, atom mapping, ellipsoid axes,
far-charge convention and continuum model form a cryptographic cluster
contract. If a solvent molecule crosses the electronic-region boundary, the
frame starts a new cluster rather than changing the electronic dimension.

## Excited-state manifold

For a small retained diabatic manifold, MATRIX evaluates

```
H_k(R,Q) = H_AI,k + H_TB(R,Q) - H_TB,k
```

and diagonalizes this corrected matrix. State descriptors (transition or
difference densities supplied through the APOC contract) determine the exact
one-to-one permutation and phase. A low descriptor overlap is a hard cluster
split/space-expansion condition. Analytic root gradients are contractions of
the corrected Hamiltonian derivative with its eigenvectors. Minimum root
gaps are returned so that near-degenerate subspaces can be treated explicitly.

## Scaling contract

The per-frame multistate correction costs `O(m^3 + 3*N*m^2)` for `m` retained
states and `N` explicit atoms; `m` is fixed by the cluster protocol. The
resident ground-state path and nuclear contractions use sparse pair domains.
The SF-TDA gradient now uses one reverse contraction and one persistent
geometry context for all roots; it no longer performs `O(NAO^2)` complete
electronic rebuilds. End-to-end linear-scaling qualification additionally
requires a bounded localized excitation space and sparse adjoint response.
Canonical all-to-all occupied/virtual selection must not be reported as
linear scaling.

The approved KEYMAKER manifest is `beyond-pmm-tight-binding.v1`. Its
scientific implementation is `matrix_gfn2.beyond_pmm`.

Closed-shell absolute sTDA qualification uses `read_wfn_xtb` so the resident
kernel and Grimme `std2` receive the identical `xtb4stda` orbital reference.
The reproducible saccharin qualification is stored in
`validation/gfn2/saccharin_closed_shell_stda_same_wfn_parity.json`. This
certifies the TDA kernel, not an identity between the distinct MATRIX-GFN2 and
Grimme `xtb4stda` ground-state parametrizations.
