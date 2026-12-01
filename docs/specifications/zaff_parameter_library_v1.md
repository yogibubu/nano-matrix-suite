# ZAFF transferable parameter library v1

## Scope

ZAFF is one force-field architecture with three resolution regimes:

1. **universal**, from periodic atomic priors and physical combination rules;
2. **class-specific**, from continuously interpolated donor libraries;
3. **molecule-specific**, from QM refinement of either preceding level.

The inference route is an independent axis. Physical heuristics, QM fitting
and, once sufficient in-domain data exist, machine learning may supply
parameters or bounded residuals. Every route remains inside continuous ZAFF
functional forms with the required dissociation, periodic, coalescence and
long-range limits. ML never replaces this physical shell with an unconstrained
energy model.

The transferable library and the compiled-field registry are separate layers.
The library supplies molecule-independent starting values and regularized
priors.  The registry stores a compiled field for one exact ORACLE topology,
atom order, charge and multiplicity.

The first transferable domains are hydrocarbons, amino-acid functional groups
and neutral sugars.  Coverage is fail-closed.  LINK, SENTINEL and ORACLE use
xTB/GFN-FF when no exact compiled field exists and the transferable compiler
cannot cover every required term.

## Initial diagonal field

- Bond stretches use the published MM3-to-Morse table and continuous
  ORACLE-synthon interpolation.
- Bends and Fourier torsions are imported from MATRIX's resident, hash-pinned
  official AmberClassic `gaff2.dat`. Its version banner, package path, upstream
  commit, SHA-256 and third-party license are recorded. Runtime access is local
  and never downloads the catalogue. An explicit file is only a reproducibility
  override.
- GAFF 12-6 atomic non-bonded parameters are interpolated continuously in
  synthon coordination, pi character and atomic charge. Mixed pair minima and
  curvatures are transformed to the ZAFF Exp-PE modified-Morse polynomial.
- Bends and torsions use the existing ZAFF `BondOrderRadialFactor`; they
  vanish continuously when any supporting bond dissociates.
- Electronic observables are selected as a pair. Complete CM5 charges and
  complete Mayer bond orders form the preferred QM level. If either is absent,
  ORACLE generates the entire fallback level: electronegativity charges and
  Pauling bond orders. ZAFF consumes the selected pair and never mixes levels.
  CM5 may be evaluated on the full molecule or assembled from complete,
  nonoverlapping fragments, but it is accepted only with matching Mayer data.
- Atom lists are used for short-range pairs and Laplace FMM is selected for
  large-system electrostatics by the resident ZAFF runtime policy.

For every atom, ORACLE synthons define normalized memberships over all
element-compatible donor types. The dominant GAFF or MM3 label is diagnostic
only. Bending, torsional and nonbonded parameters use products of compatible
atomic memberships, renormalized over available donor records; production
interpolation never uses a hard top-k truncation.

If a validated heteronuclear Morse steepness is unavailable, the default is
the geometric combination

```text
alpha_AB = sqrt(alpha_AA * alpha_BB)
```

of the synthon-interpolated homonuclear limits. It is symmetric, positive and
linear in log(alpha). The harmonic mean is a sensitivity audit only. A
compatible BDE may instead supply `alpha = sqrt(k/(2*De))`; incomplete BDE
collections are never treated as a universal periodic table.

The model contains no D4 term and no three-body repulsion. Dispersion and
short-range repulsion remain one auditable Exp-PE pair potential whose
parameters vary with the synthon.

## Periodic-table completion

Missing elements are not assigned copied GFN-FF parameter tables. ZAFF fits
local trends to its own validated elemental parameters using the canonical
ORACLE descriptors: period, group, block, atomic electronegativity and atomic
polarizability (with an explicit series coordinate for lanthanides and
actinides). Positive parameters are fitted in logarithmic form. Every estimate
reports its contributors, local validation error, distance to the nearest
known element and propagated uncertainty.

An interpolated value is promoted only when it is bracketed along a chemically
coherent axis and its uncertainty is below the configured threshold.
Unbracketed extrapolation is retained only as an auditable prior; it cannot
silently make a transferable field complete, so LINK, SENTINEL and ORACLE
retain the GFN-FF fallback.

The v1 distribution does not yet contain validated ZAFF elemental series
outside the initial organic domains. The estimator and its
leave-one-element-out uncertainty audit are executable, but cannot manufacture
those missing observations; unsupported elements therefore still fail closed
to GFN-FF.

No second coordination model is introduced. Molecular compilation consumes
the existing ORACLE `AtomicSynthons`: continuous CNA, C1-interpolated effective
covalent radius, canonical electronegativity, atomic/environmental
polarizability and bond-order components. ORACLE also owns cycle perception;
SMITH owns the ring-coordinate construction. ARCHITECT consumes the resulting
SMITH CHARM coordinates directly and records their complete primitive
expansions. The GFN-FF coordination/radius formula is therefore scientific
guidance for the periodic prior, not a second runtime implementation.

## Primitive and SONIC charts

ZAFF may be fitted and evaluated in the individual primitive chart or in a
selected SMITH SONIC chart. The choice and the exact primitive expansion of
every SONIC are serialized with the field. Bond stretches are invariant under
that choice: every stretching remains an individual, uncombined primitive.
SONIC transformations may combine bends, out-of-plane/ring coordinates and
torsional coordinates, including the CHARM ring-puckering block, but never
stretchings.

The local construction has no coordination ceiling. Recognized coordination
polyhedra use symmetry templates; arbitrary high coordination falls back to a
rank-revealing local SVD. Active transition-metal coordinates include
metal--ring/interaction-center distances and symmetry-adapted metal--ligand
coordinates. Rings use CHARM in new ZAFF fields.

An optional united-atom zoom level may condense a methyl `(C,H,H,H)` group to
one `CH3` site. Charge and polarizability are summed exactly and the force
mapping is serialized. The all-atom representation remains the default and
the group can be reopened without changing unrelated parameters.

## Central field partition and selection metric

The energy is partitioned into:

```text
V(R) = V_collective(R) + V_local(R; ORACLE(R))
```

`V_collective` is independent of the perceived topology and acts on every
pair. It never distinguishes hard 1-2, 1-3, 1-4 or intermolecular classes.
Continuous analytic switches and the nonstandard radial forms determine the
physical regime. `V_local` adds symmetry-aware stretches, bends, torsions,
out-of-plane terms and selected couplings, all with their required limiting
behavior.

PIC, local-SONIC and special-coordinate charts are compared using the
constrained Pareto vector

```text
(Cartesian Hessian error, mode-subspace error;
 locality radius, parameter count, coupling count, -local SONIC gain)
```

Accuracy is a gate. Among admissible models, locality, sparsity and symmetry
compression determine the non-dominated frontier; no arbitrary scalar weights
trade a large physical error for a small parameter count.

## Role in a molecule-specific fit

When QM geometry, gradient and Hessian data are available, the same library
does not replace the full ARCHITECT fit. It supplies:

1. initial nonlinear parameters;
2. positive regularization priors with term-family weights;
3. transferable values for directions not determined by the local data.

MM3 `D_e` starts the Morse fit while the target local gradient and curvature
determine `alpha` and `R0`. GAFF bend, torsion and non-bonded records are
serialized with the full-fit prior contract. Every final parameter must report
its initial value, fitted value, signed and normalized displacement and prior
weight. Priors are never hard constraints.

## Polarizable response

The primary response is local split-charge QEq/SQE on general Gaussian sites,
as frozen in
`docs/architecture/ADR-0021-ZAFF-CONSTRAINED-CHARGE-RESPONSE.md`:

```text
q(R) = q_reference + C(R) p .
```

Every column of `C(R)` transfers equal and opposite charge, so total charge is
conserved identically. Smooth channel memberships vanish with separation,
preventing the dissociation catastrophe and spurious long-range charge
transfer of conventional global QEq. Reference biases make the selected
CM5/Mayer or ORACLE charge vector stationary at its reference geometry.

Sites are affine functions of atomic positions. Ordinary atomic sites use one
unit weight; negative affine weights permit extrapolated lone-pair sites while
retaining an exact site-to-atom gradient map. Ring/interaction centers and an
optional methyl united-atom resolution use the same contract. The variational
positive-hardness system is solved by PCG, and the stationary functional
provides conservative forces through the envelope theorem.

Implemented now:

- local, smoothly switched split-charge channels;
- exact total-charge conservation;
- Gaussian Coulomb response and positive channel hardness;
- reference-stationary biases;
- analytic energy, Cartesian gradient and relaxed-response Hessian--vector
  product obtained by implicit differentiation;
- atomic and affine off-atom sites, including lone-pair geometry;
- optional united-atom methyl site construction;
- a Thole induced-dipole comparison implementation, not selected by default.

Required before declaring large-system polarization complete:

- Laplace FMM response matrix-vector products, analytic forces and analytic
  differentiated-response Hessian--vector products;
- pair-list local Gaussian and switch corrections;
- direct-versus-FMM E/G/H and size-consistency tests;
- calibration against molecular polarizabilities, charge response and
  condensed-phase observables;
- an audit against double counting with charge/synthon-dependent Exp-PE.

No global EEQ/QEq model or induced-dipole term is silently activated.

## Fast rigid-torsional exploration zoom

`FAST_RIGID_TORSIONAL` is a separate screening resolution governed by
`docs/architecture/ADR-0022-ZAFF-FAST-RIGID-TORSIONAL-ZOOM.md`. Bond lengths
and valence angles are rigid, intramolecular flexibility is restricted to
acyclic dihedrals, and intermolecular partners move as rigid SE(3) bodies. The
hot evaluator retains torsional Fourier, all-pair Exp-PE and all-pair Gaussian
electrostatic terms, but disables stretching, bending and QEq/SQE
polarization. Polarization remains mandatory in the complete ZAFF level.

LINK realizes torsion rotations and rigid poses directly. ARCHITECT then
evaluates Cartesian candidates without PIC/SONIC construction, Wilson matrices
or general back-transform iterations. Active terms provide analytic E/G/HVP;
candidate batches use deterministic parallel workers, pair lists and the same
FMM policy shared by LINK and SENTINEL. Survivors must be re-ranked after
promotion to the complete polarizable field.

## Intra/intermolecular continuity and reactive extension

ZAFF does not encode an intra/intermolecular flag. The all-pair collective
field, smooth switches and local perception apply unchanged through association
and dissociation. A future multi-state EVB layer will combine complete ZAFF
diabatic states with smooth couplings, enabling transition-state and reactive
paths without changing the single-state force-field contract. EVB is specified
as an extension and is not yet an active runtime.

## GFN-FF functional-form audit

GFN-FF does not provide one universal group/period equation for all of its
parameters. Its implementation combines element-specific tables, visibly
regular sequences for some transition and inner-transition series, and
elemental combination rules. ZAFF therefore reuses only the transferable
mathematical structure and validates each inferred element by local
leave-out/error controls.

The GFN-FF Gaussian bond term is not adopted because ZAFF already has the
interpretable dissociative Morse form. GFN-FF distance damping of bends and
torsions is also not adopted: the existing ZAFF bond-order radial factors
already provide the same required limiting behavior with ORACLE descriptors.
Three-body repulsion and D4 are excluded by design. The constrained
split-charge response follows the preceding paired-level contract.
