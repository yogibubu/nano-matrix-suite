# Curvilinear ring coordinates for SMITH

## Scope and status

This note defines the implementation contract for a new standalone study.  It
is not part of the ARCHITECT/SONIC optimizer manuscript.

SMITH now distinguishes five roles:

1. `TRIANGULAR_FLAP` is the default working chart for optimization, selective
   Hessian transformation and local-coordinate diagnostics;
2. `LOCAL_OUT_OF_PLANE` retains the previous Fourier combinations of local
   out-of-plane angles as an explicit compatibility mode;
3. `CHARM` (Cyclic Height-Averaged Ring Modes) is a smooth global working and
   verification chart whose six-membered limit generalizes a published
   cyclohexane example; ARCHITECT selects it as the native ring block for new
   ZAFF force-field surfaces;
4. `ENDOCYCLIC_DIHEDRAL` is readable only as a legacy/deprecated mode;
5. Cartesian Cremer--Pople (CP) components remain canonical descriptors and
   sampling labels, not default working coordinates.

The scientific claim is deliberately limited: triangular flap coordinates are
better suited to *local operational use* because they are minimal,
curvilinear, angular and sparse.  CP components remain better conditioned in
the present numerical corpus and remain preferable as global shape
descriptors.  The implementation does not claim universal superiority.

## Literature boundary

Cremer and Pople introduced the canonical mean-plane height representation
[@CremerPople1975].  Analytic first and second Cartesian derivatives are
available [@ZouTaoKraka2020], so analyticity alone is not a new advantage.
Hill and Reilly introduced an exact $N-3$ triangular decomposition and showed
the six-membered construction explicitly [@HillReilly2007].  Their supporting
program uses alternating atoms as the reference triangle of cyclohexane.
Hill--Reilly angles were subsequently used as collective variables in adaptive
reaction-coordinate-force calculations [@BarnettNaidoo2009;
@BarnettWilkinsonNaidoo2010; @BarnettNaidoo2010Metric] and are recommended for
force calculations in molecular simulation.  Chan, Hutchison and Morris
classify mean-plane, triangular and torsional families explicitly
[@ChanHutchisonMorris2021].

The exponential-map/quaternion split is also standard rotational geometry:
the exponential map is a minimal local parameterization
[@Grassia1998ExponentialMap], while unit quaternions provide stable finite
composition [@Shoemake1985QuaternionCurves].  Their use on the triangular-flap
dual tree, rather than as generic rigid-body orientation variables, is the
construction adopted here.

The new content is the combination of:

- a topology-only balanced triangulation valid for arbitrary $N$;
- a reproducible canonical ring origin and orientation;
- exponential-map working variables with quaternion finite rotations;
- analytic $B$ and $B'$;
- point-group closure in the Cartesian $B$-row representation;
- Python/Fortran parity and explicit compatibility/deprecation policy;
- comparison against CP, local-U Fourier and torsional Fourier charts.

No prior source located in the survey provides this complete combination.

## Cyclic Height-Averaged Ring Modes (CHARM)

Marenich, Brothers, Hratchian and Frisch used four-plane averages of Gaussian
`H` heights for the two axial carbons in a cyclohexane chair-to-chair scan
[@MarenichBrothersHratchianFrisch2025].  The generic construction implemented
here is explicitly derived from that example.  The source example and its
attribution are theirs; the extension to every target atom, arbitrary ring
size, exact $N-3$ reduction and polycyclic global rank selection are new.

For target vertex $t$, all non-target vertices form the ordered reference
pool, except that an even ring with $N\geq6$ omits the unique antipode.  Cyclic
triples separated by approximately one third and two thirds of the pool are
deduplicated and orientation fixed.  Their mean signed height is $h_t$.
Projecting the $N$ source heights on real cyclic Fourier modes $m\geq2$ removes
plane translation and the two tilts and gives exactly $N-3$ rows.  At $N=6$
this reproduces the four leave-one-out plane averages in the published
example exactly.

The primitive identity $H=-R\sin U$ supplies analytic $B$ and $B'$ from the
analytic stretch and out-of-plane-angle kernels.  Height rows are global, so
they are not the sparse force-field default, but the numerical audit shows
strong conditioning for seven- and eight-membered rings.

## Polycyclic assembly

Each canonically ordered elementary cycle is treated as one source domain.
The rule is unchanged for fused rings (shared edge), spiro systems (shared
vertex), bridged rings and cages (shared paths).  Per-cycle $N_r-3$ candidates
are concatenated with any explicit bridge/butterfly/spiro modes and then
selected by a global rank-revealing operation on their Cartesian $B$ rows.
Consequently shared physical motions are counted once; the polycyclic
dimension is never assumed to be the sum of isolated-ring dimensions.

## Balanced triangular decomposition

Let the canonically ordered ring be
$\mathcal R=(\mathbf r_0,\ldots,\mathbf r_{N-1})$.  Write

\[
N=3q+s,\qquad s\in\{0,1,2\}.
\]

The three positive cyclic gaps are

\[
g_k=q+\mathbf 1_{k<s},\qquad k=0,1,2,
\]

and the reference vertices are

\[
a_0=0,\qquad a_1=g_0,\qquad a_2=g_0+g_1.
\]

Thus the gaps differ by at most one.  For $N=6$, the anchors are
$(0,2,4)$, exactly the alternating Hill--Reilly reference triangle.  For
$N=5$, there are two flaps; for $N=6$, three; and in general $N-3$.

Each boundary arc between two anchors is triangulated as a fan from its first
anchor.  The reference triangle is the root of the dual tree.  Every other
triangle shares one oriented hinge edge with its parent.  If the parent and
child faces are $(p,j,k)$ and $(j,k,c)$, respectively, the working
coordinate is the signed incidence angle

\[
\theta=\operatorname{atan2}\!\left[
 \hat{\mathbf e}_{jk}\cdot(\mathbf n_p\times\mathbf n_c),
 \mathbf n_p\cdot\mathbf n_c
\right],
\]

where

\[
\hat{\mathbf e}_{jk}=\frac{\mathbf r_k-\mathbf r_j}
 {\lVert\mathbf r_k-\mathbf r_j\rVert}
\]

and the two unit normals use the face orientations prescribed by the canonical
tree.  The code evaluates the algebraically equivalent four-point `atan2`
kernel used for an analytic dihedral.  This does not make the coordinate an
endocyclic torsion: the central edge is normally a triangulation diagonal and
the coordinate denotes incidence between triangular planes.

## Exponential map and quaternion action

The independent variable is the one-dimensional exponential coordinate

\[
\boldsymbol\omega_k=\theta_k\hat{\mathbf e}_k.
\]

Its finite action is represented by the unit quaternion

\[
Q_k=\exp(\boldsymbol\omega_k/2)
=\left(\cos\frac{\theta_k}{2},
\hat{\mathbf e}_k\sin\frac{\theta_k}{2}\right).
\]

The scalar part is chosen non-negative in the principal chart, removing the
$Q\equiv-Q$ storage ambiguity.  Quaternions are not independent coordinates:
that would introduce a unit-norm constraint and four variables per hinge.
They are used for stable composition and reconstruction, whereas gradients,
Hessians and force-field parameters refer to $\theta_k$.

## Analytic B and B-prime

For a flap quartet $(p,j,k,c)$, define the usual projected bond vectors

\[
\mathbf b=\mathbf r_k-\mathbf r_j,\quad
\mathbf v=(\mathbf r_p-\mathbf r_j)
 -\hat{\mathbf b}[\hat{\mathbf b}\cdot(\mathbf r_p-\mathbf r_j)],
\]

\[
\mathbf w=(\mathbf r_c-\mathbf r_k)
 -\hat{\mathbf b}[\hat{\mathbf b}\cdot(\mathbf r_c-\mathbf r_k)].
\]

Then

\[
x=\mathbf v\cdot\mathbf w,\qquad
y=(\hat{\mathbf b}\times\mathbf v)\cdot\mathbf w,\qquad
\theta=\operatorname{atan2}(y,x).
\]

For any Cartesian variable $X$,

\[
\frac{\partial\theta}{\partial X}
=\frac{x\,\partial_X y-y\,\partial_X x}{x^2+y^2}.
\]

The second derivative follows by differentiating the same quotient.  SMITH
uses the closed analytic first derivative, while ARCHITECT evaluates the
identical expression with second-order automatic differentiation.  This is an
analytic $B'$, not finite differentiation.  Central differences are retained
only as an independent test oracle.  Tests cover every flap of distorted
5-, 6-, 7- and 8-membered rings and require symmetric $B'$ and agreement to
within $3\times10^{-6}$ in the present Cartesian units.

## Symmetry closure

A minimal triangulation privileges one root face and is not closed under a
literal permutation of its primitive labels.  It is nevertheless closed at a
reference geometry in the physical tangent space.  If $B_s$ contains the
source flap rows and $C_g$ is a Cartesian point-group operation, SMITH obtains
the coordinate representation $T_g$ from

\[
B_s^{\mathsf T}T_g\simeq(B_sC_g)^{\mathsf T}
\]

by rank-checked least squares.  Character projectors act on $T_g$, and the
resulting symmetry-adapted combinations are converted back into the original
minimal flap basis.  This prevents spurious irreducible representations from
an overcomplete orbit of alternative triangulations.  Ring reversal and a
change of canonical origin are allowed only through the corresponding
invertible tangent-space transformation.

For one-dimensional irreducible representations of $D_{nh}$, conventional
$B_1/B_2$ labels depend on whether the in-plane reference axis passes through
atoms or bonds.  The MATRIX axis convention and canonical ring origin are
stored so that the label is reproducible; the physical subspace is invariant.

## Numerical audit

`tools/analysis/analyze_ring_coordinate_models.py` generates 24 distorted geometries
for each ring size $N=5,6,7,8$.  The complete samples and summary are stored
under `docs/papers/supporting/ring-coordinate-audit/`.

The current results do not support the assertion that flap coordinates are
best conditioned.  Cartesian CP components have median condition numbers very
close to one.  Flap medians are 1.37, 1.09, 2.26 and 2.91 for $N=5,6,7,8$,
respectively, and all sampled blocks retain exact rank $N-3$.  Their clear
advantage is locality: every unsymmetrized row touches exactly four atoms,
whereas CP and both Fourier alternatives become ring-global.  The normalized
rowwise coupling to bond-stretch and valence-angle derivatives is also smaller
than CP for the 6--8 member corpus, but not uniformly for $N=5$.

Accordingly, the paper must say:

> CP is the better canonical and numerically orthogonal descriptor; balanced
> triangular flaps provide a sparse curvilinear operational chart that is more
> natural for local force-field and Hessian models.

## Implementation contract

Ordinary (non-ring) umbrella coordinates follow Gaussian's exact ordering and
sign convention: `U(i,j,k,l)` has center `i`, the `j-i-k` plane and
out-of-plane atom `l`, with
$U=-\arcsin(H/R_{il})$. The signed height `H(i,j,k,l)` is accepted as an
explicit Gaussian-native primitive with analytic $B$ and $B'$, but automatic
coordinate generation continues to select the scale-free angular `U`.
The two must not be included simultaneously for the same local motion.

- Python option `ring_puckering_model="triangular_flap"` is the default.
- ARCHITECT's ZAFF construction explicitly requests
  `ring_puckering_model="charm"`; this does not change the SMITH/LINK
  optimization default, and frozen `#GIC` definitions are consumed unchanged.
- `ring_puckering_model="local_out_of_plane"` is compatibility mode.
- `ring_puckering_model="charm"` selects Cyclic Height-Averaged Ring Modes.
  The former person-named selectors remain deprecated compatibility aliases.
- `ring_puckering_model="endocyclic_dihedral"` emits a
  `DeprecationWarning` and records `STATUS=LEGACY_DEPRECATED`.  A fresh
  construction also checks its analytic Wilson-block rank; if it is below
  `N-3`, SMITH emits `STATUS=LEGACY_RANK_DEFICIENT` and selects the
  triangular-flap chart explicitly.
- Fortran uses the default flap model; `RINGU` selects compatibility and
  `RINGH` selects CHARM, while `RINGD` selects
  legacy/deprecated behavior.  The frozen validation establishes systematic
  rank loss for `N=11`--16, so the Fortran generator conservatively redirects
  every fresh `RINGD` construction with `N>10` to triangular flaps and records
  the same status and fallback.
- Existing serialized `#GIC` restart definitions are parsed as written and
  are never regenerated or rewritten by this fallback policy.
- Native Fortran output labels flap incidence as `F(p,j,k,c)`.  Gaussian
  export translates it to the mathematically equivalent `D(p,j,k,c)` because
  Gaussian has no flap primitive.
- Geometry-dependent bond-order weights are forbidden in the coordinate
  definition.  Chemical stiffness belongs in the force field or
  preconditioner.
- Derived `QPck/PhiP` variables are generated only for the U-Fourier
  compatibility chart.  Independent flap angles are not paired according to
  an arbitrary tree order.

## Completed publication validation

The paper remains strictly about rings.  No $XY_3$ or disconnected-fragment
benchmark belongs in this study.  The validation protocol is frozen in
`benchmarks/smith/ring_validation/protocol.json` and all five gates have been
executed:

1. derivative, rigid-motion-invariance and rank tests for distorted
   monocycles from four through sixteen atoms;
2. canonical-domain and global-rank tests for fused, spiro, bridged and cage
   graphs;
3. the existing 96-geometry conditioning/coupling audit for $N=5$--8;
4. the complete cyclohexane chair-inversion path, supplemented by matched
   back-transformations for cyclopentane, tetrahydrofuran, oxane, decalin,
   spiro[4.5]decane and norbornane;
5. a compact Hessian-locality comparison on cyclopentane, tetrahydrofuran,
   cyclohexane and oxane, using one reference and one displaced conformation.

The active charts pass the derivative gate for $N=4$--16; the legacy dihedral
control loses rank for $N=11$--16.  Topology passes 21/21 cases, conditioning
retains rank in all 480 blocks and all 35 matched back-transformations converge
in four iterations.  The eight-Hessian GFN2-xTB screen gives the smallest
median normalized ring--skeleton coupling and strict four-atom support for
flaps, but not the smallest coefficient count at 99% reconstruction.  It
therefore supports structural locality, not quantitative force-field transfer.
Detailed records and acceptance summaries are in
`benchmarks/smith/ring_validation/results/`.

The separate four-point definitive-level gate under
`benchmarks/smith/ring_qm_gate/` completed with canonical MP2/cc-pVTZ analytic
energies and gradients from ORCA 6.1.1.  All four published landmark
geometries are nonstationary at that level: maximum gradients span
`2.83e-3`--`3.14e-3 Eh/bohr`, compared with the frozen `3.00e-4` limit.
Therefore no MP2 Hessian was requested.  The next calculation is constrained
optimization of those landmarks, not a denser grid.

### Cyclohexane chair-inversion path

The primary finite-displacement gate follows the complete path used by
Marenich, Brothers, Hratchian and Frisch:

`D3d chair -> C2 half-chair -> D2 twist-boat -> C2v boat -> D2 twist-boat -> C2 half-chair -> D3d chair`.

The reference paper uses one molecule-specific `Gcyc` scan coordinate and two
empirically adjusted constraints. MATRIX instead stores each landmark in the
same three-dimensional frozen SONIC ring block and generates consecutive
targets with `matrix_smith.build_sonic_ring_path`. Periodic flap components
follow their shortest signed displacement; nonperiodic height components are
interpolated directly. The path label is normalized metric arc length and is
not used as a polynomial energy variable.

Branch selection is a separate, general operation. ORACLE enumerates and
serializes each labelled ring and ring-system automorphism orbit in
`#TOPOLOGY [AUTOMORPHISMS]`. Every map preserves atom, bond, synthon and ring
incidence labels and must extend to an automorphism of the complete molecular
graph. SMITH reads this frozen contract; `labelled_graph_automorphisms` remains
only as a compatibility facade for older callers.
`select_minimum_cost_path_variants` uses global
dynamic programming to choose the continuous representative sequence. The
default cost is the Kabsch-aligned Cartesian ring-shape distance, independent
of the selected working-coordinate family. Initial and final atom mappings
are fixed singleton candidate groups, which preserves the requested endpoint
sector. `cyclic_ring_automorphisms(N)` supplies the complete `2N` orbit only
for an unlabelled isolated cycle; substituted and polycyclic graphs must pass
the chemically admissible ORACLE automorphisms instead.

At each target LINK must constrain the complete three-coordinate ring block
and relax every coordinate outside it. Acceptance requires:

1. continuous realization of all images with no branch jump;
2. `D3d` chair and `D2` twist-boat landmarks with Hessian index zero;
3. `C2` half-chair and `C2v` boat landmarks with Hessian index one;
4. nonzero overlap of the imaginary mode with the SONIC ring subspace;
5. recorded SONIC constraint residual, Cartesian residual, iteration count,
   failures and ring-block singular values for every image;
6. conformation assignment from Cartesian Cremer-Pople descriptors;
7. identical protocol for the default triangular-flap and CHARM height
   charts.

This is a general landmark-string protocol. Only the cyclohexane landmark
names and symmetries are molecule specific; the implementation accepts an
arbitrary number of ring coordinates and a globally reduced polycyclic block.

### Oxolane pseudorotation

The less symmetric five-membered-ring test uses oxolane. ORACLE returns two
admissible maps rather than the ten maps of an unlabelled five-cycle. The two
RPck targets follow a complete metric-circular pseudorotation generated by
`build_sonic_pseudorotation_cycle`; its constant amplitude is defined with
the local metric `(B B^T)^-1`, so it is invariant to coordinate scaling.
Nine images include the repeated closing target. Both flap and Frisch-height
charts complete all GFN2-xTB evaluations and close within `1.3e-10` Angstrom
in ring Cartesian RMS or better. The maximum ring-block condition numbers are
1.501 and 1.107, respectively. These are coordinate diagnostics and vertical
xTB screening values, not final conformational barriers.

The completed 25-image GFN2-xTB screening gives 25/25 converged constrained
optimizations for both charts. The flap and height runs require 203 and 212
electronic evaluations, respectively. Maximum initial target residuals are
`1.1e-13` and `9.4e-15`; maximum frozen-ring drift after relaxation is
`1.9e-8` and `3.8e-8`. Maximum ring-block condition numbers are 1.168 and
1.948. Relative landmark energies in kcal/mol are:

| Landmark | Flap | Height |
|---|---:|---:|
| half-chair | 11.051 | 11.045 |
| twist-boat | 5.303 | 5.286 |
| boat | 6.383 | 6.375 |

These values validate realization and constrained optimization only. Final
barriers and Hessian indices require the selected QM level.

Citation records are maintained in `bibliography/ring-puckering.bib`.

### Complete substituted-ring reconstruction

The production reconstruction entry point is
`matrix_gui.RingReconstructionWorkflow`; it is exposed by Keymaker in both its
graphical and terminal interfaces. The workflow is deliberately split across
program boundaries:

1. ORACLE perceives and canonically orders the rings and complete bond graph.
2. SMITH cuts the selected cycle and classifies each remaining connected
   component by the number of selected-ring anchors.
3. Every mono-anchor component is detached and later transported rigidly by
   the proper rotation between its old and new local ring frames. This covers
   ordinary, geminal and heteroatom substituents as well as a complete second
   ring at a spiro atom.
4. Multi-anchor fused and bridged components invoke a coupled solve over all
   atoms of the connected ring block; every internal block bond and shared
   atom is represented once.
5. ORACLE re-perceives the complete output and Keymaker accepts it only if the
   target, every molecular bond, component rigidity and entire bond graph pass.

The executable gate is
`benchmarks/smith/substituent_repositioning/run_validation.py`. Its single,
geminal, heterocyclic and spiro cases all pass with a maximum rigid-body
distance error of `1.78e-15` Angstrom. The output manifest records every
component and both ORACLE stages; no molecule-specific atom list is used.
The compositional gate in
`benchmarks/smith/substituted_polycyclic_reconstruction/run_validation.py`
then exercises coupled reconstruction and heavy-substituent transport in the
same call on stereochemical fused methyl-decalin and bridged
chloro-norbornane. Both preserve the complete graph and all six specified
tetrahedral volume signs.
