# Fixed pyridine in TIP3P-FB water

This application reuses ARCHITECT preparation, the MIFUNE rigid-water engine and
the KeyMaker simulation bridge. The published solute model is from Pagliai,
Mancini, Carnimeo, De Mitri and Barone, J. Comput. Chem. 38, 319 (2017),
DOI 10.1002/jcc.24683: OPLS-AA Lennard-Jones parameters, the published charges,
and a massless charge site 0.38 angstrom outside the nitrogen. Geometric sigma
and epsilon mixing is retained. The model was explicitly authorized by the user.

`examples/pyridine_explicit_solvent/fixed_pyridine_water.py` reuses the established
TIP3P-FB/whole-system reaction-field evaluator. The charge site is not an MD atom;
its position derivative is contracted onto its three defining physical atoms.
The original indole evaluator is unchanged.

The shared preparation/qualification/launch helpers accept the physical atom
count and a field factory. Their original indole defaults are retained. The
pyridine factory is `pyridine_keymaker:build_engine`. Four replicas use two
KeyMaker shell units, a fixed PCS2 solute, 300 K and 0.5 fs steps, followed by
100 ps equilibration and 100 ps production per replica. Production reuses the
complete equilibrated checkpoint and remains a separate qualified handoff.

The user authorized bisection of the spherical-parent preparation density after
the original multiplicative correction oscillated. Seeds, boundary dimensions,
field and final integer density tolerance remain fixed. This is a preparation
option, not a solvent-model or boundary refit.

Field qualification checks the virtual-site derivative against finite
differences, whole-water translations/rotations, and an independent OPLS pair
sum. The existing integrator qualification checks the preserved reference map,
200-step NVE conservation, CPU/MPS parity and bitwise stochastic restart for
every replica. Existing fixed gates remain unchanged.
# Production handoff

After all four 100 ps equilibration segments finish, reuse
`start_production.py` with the factory stored in each KeyMaker engine
configuration. The solute atom count comes from the saved rigid topology;
the massless lone-pair site remains internal to the force field. Select N(0)
as an acceptor and supply no donor pairs. Copy the complete restart without
changing momenta, random-number state or cached forces, and validate it with
the same engine before the authorized 100 ps production segment. The original
indole defaults retain N(0)--H(9) as a donor. Replay of the original indole
handoff and comparison of all diagnostic arrays qualify this generalization.

## Four hydration classes

The user explicitly selected four pyridine classes: zero, one, two, and at
least three distinct waters donating O--H...N contacts. CYPHER retains the
existing geometric definition (H...N <= 2.5 angstrom and O--H...N >= 135
degrees), six nearest oxygen distances for each physical solute atom, and
nearest-to-descriptor-centroid sampled representatives. The massless charge
site remains part of the force field, not an additional physical acceptor.
Only the discrete partition changes: the rare three- and four-water cases
share the last class. All 4000 frames retain their physical weights.

`cluster_hydration.py --hb-classes-4 --previous-clusters ...` first replays the
preserved seven-cluster pyridine result and the demonstrated indole protocol.
It then uses the same CYPHER owner to obtain one group per approved class.
The four-class output is separate from the seven-cluster archive. Electronic
QM regions and new electronic calculations are not selected by this stage.
