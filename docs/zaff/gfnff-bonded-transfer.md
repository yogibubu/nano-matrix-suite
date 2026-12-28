# GFN-FF element/context bonded transfer to ZAFF

`matrix_zaff.gfnff_bonded_parameters` supplies versioned general priors from
xTB 6.8.0 commit `4b8c987066c7e9bd0c2b727ce026fb9a581c273a`.
The packaged JSON records upstream URLs, SHA256 hashes and LGPL attribution.
Bond strengths, center/ligand angular factors, electronegativities, metal/group
classification and bond-radius/CN coefficients cover Z=1--103. Z=104--118 keep
the existing generic periodic prior; they are outside upstream GFN-FF coverage.

The nano-MATRIX seed compiler uses this transfer when MM3 bond interpolation or
GAFF angle interpolation is unavailable. Existing library parameters retain
precedence. MOUSE packages the same resolver and source data for standalone
consumers; molecular authoring remains in MATRIX-ARCHITECT.

No complex-specific fit, qualified-radial-library lookup or electronic job is
involved. Arbitrary finite nonnegative bond coordination is accepted; angular
coordination must be at least two. Lanthanide coordination is not restricted to
LnX3. All quantities are frozen at compilation, preserving intrinsic synthons.

## Explicit adaptation

The source Gaussian depth and curvature use element factors, metal/ligand
corrections, CN weakening and EN-dependent exponent. ZAFF bond
order continuously interpolates source single/double/triple strengths.
Source D3 CN is replaced by frozen ZAFF topological CN. Source bond radii include
the general/metal/heavy-atom shifts and Ln/An halide scales. Angstrom conversion
uses 0.529177210903; decimal source coefficients are retained at double precision.

The positive inverse-power ZAFF stretch preserves source depth, r0 and K2.
Its K3/K4 follow ZAFF, not the Gaussian. The source angular amplitude is mapped
to the same local K2 before the existing ZAFF radial damping: nonlinear
`k_record = amplitude*sin(theta0)^2`, linear `k_record = amplitude`.
For metal centers, CN=2/3/4 uses linear/trigonal/tetrahedral geometry, higher CN
uses 90 degrees; an observed angle above the source 160-degree threshold selects
the linear branch once. Other centers retain their ZAFF synthon reference angle.
This mapping is an adaptation, not a reconstruction of GFN-FF topology.
Source Hückel, ring, eta, bridge, hydrogen-bond and metallic-character corrections
are not synthesized from guessed data. ZAFF topology, nonbonded Exp-PE and
intrinsic torsions remain their existing owners.

## Charges and 1-2/1-3 contacts

CM5 is the default. Source bonded polarity factors are neutral in this mode:
the upstream linear angular correction is fitted to topological EEQ and can
become negative when fed large CM5 charges. No clipping or complex-specific
refit is used. The resolver can reproduce that correction only with explicit
`charge_model="GFNFF_TOPOLOGICAL_EEQ"` and source topological charges; these
are distinct from the geometry-dependent EEQ electrostatic solution. Gaussian
electrostatics remains active at every pair, including bonded 1-2 and angle 1-3
contacts. No exclusion or extra point-charge energy is introduced. Consequently
source parameter transfer alone does not establish that the balance with ZAFF
electrostatics has independent QM accuracy.

GFN-FF charges remain an explicit alternative for lanthanide-containing systems.
Use `update_gfnff_lanthanide_eeq_layer(numbers, prepared_671_layer)` to update the
Ln coefficients on a prepared molecular EEQ layer, then
`attach_gfnff_components_to_zaff(seed, components=('eeq',), coordination=..., eeq=...)`.
The prepared layer retains ligand parameters and molecular corrections; this
is not an isolated substitution of Ln charges into an otherwise unbalanced CM5
vector. Fragment-charge constraints are retained. The runtime replaces the
CM5 electrostatic evaluation with one Gaussian EEQ evaluation, retaining all
pairs. It does not add EEQ on top of CM5. No automatic charge switch occurs.

Every generated prior declares `SOURCE_TRANSFER_NOT_QM_QUALIFIED`. Numerical
source/derivative checks do not qualify a new complex for PES-guided acquisition,
capture or spectroscopy. Existing independent qualifications remain bound to
their original frozen model bytes.

## CM5 torsional construction, version 2

`ZAFF_CM5_TORSION_TRANSFER.v2` transfers the neutral source torsional
prefactor. GFN-FF's `qfacTOR` uses its fixed topological EEQ charges; substituting
CM5 into that empirical factor magnifies ionic torsional barriers. CM5 remains
the electrostatic charge model, including Gaussian 1-2 and 1-3 contacts.

A super-unit Mayer order on a metal coordination bond does not establish a
Huckel pi bond. Such bonds retain the sigma torsional family without the
Mayer-excess pi enhancement or organic sp3 special cases. Nonmetal pi and
saturated central bonds retain their distinct periodicities.

The native GFN-FF tlist is a cross-terminal order, equivalent under reversal
to `(0,2,1,3)` for a chemical path `(0,1,2,3)`. Source reference damping,
serialized kernel atoms, synthon keys and runtime radial factors must all use
that same order. The chemical path remains explicit as `chemical_atoms`.
Amplitude screening applies to the undamped source coefficient, preserving
small but valid damped terms.

Recompile seed torsions to apply this construction to an existing serialized
model. Local verification uses only an already completed QM Hessian and four
classical E/G/H calls; no complex-specific fit is introduced. This fixes the
identified torsional anomaly, not independent residual errors in other term
families or universal QM accuracy.
