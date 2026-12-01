GENERAL IMMUTABLE KEYMAKER ROVIBRATIONAL PROTOCOLS
User authorization: 21 November 2026.

Canonical resources, distributed by matrix-core:
  trinity-nonpolynomial-kinetic.v1
  trinity-rovibrational-intensity-convergence.v1
Catalog: keymaker_protocol_catalog_v24.json. Historical manifests and v23
are preserved byte-for-byte. Changes require a new approved protocol version.

Scientific ownership
--------------------
matrix_trinity.polyspherical_kinetic owns the exact finite-SOP kinetic
producer, physical measure, local modal integrals and PDVCI interface.
matrix_trinity.rovibrational_protocol freezes plans and qualifies evidence.
PDVCI selects/dresses variational configurations. The tensor variational
backend represents states with MPS/MPOs. They are distinct solvers of a
common Hamiltonian, not two definitions of molecular kinetic energy.

The older PDVCI CurvilinearMetricExpansion truncates the metric at G''.
It remains an explicitly declared perturbative approximation. The new
producer retains full nonpolynomial dependence. A change of body frame
also transports dipoles and rotational wavefunctions; bare/effective H31
terms are not added again to an already complete kinetic operator.

Frozen plan
-----------
Use freeze_native_kinetic_plan with the resolved protocol SHA256. Bind the
geometry, atom order, masses, coordinates/units, frame, PES, DMS and
acquisition by content hashes. Keep the complete source force. Declare
targets, actual solver, per-axis finite refinement ladders, maximum stages,
verified Oracle/MAC-STUDIO policy and checkpoint resumption. New QM jobs
are forbidden under this numerical plan. Altering a frozen plan is rejected.

Qualification
-------------
qualify_native_kinetic compares the metric, inverse Jacobian, density,
geometry derivatives, all weak-form blocks and vector-frame transport
against independently generated Cartesian references. Its result always
states molecular_accepted=false: algebra alone does not qualify a spectrum.

qualify_intensity_convergence requires the same plan and model in every
record, original-SOP residuals, source-operator/property comparisons,
root/polyad tracking and all targeted weak/bright line amplitudes. Five
independent control axes cover variational space, modal quadrature, domain,
dipole representation and operator representation. Each axis can use a
direct refinement or a content-bound owner-certified response bound.
This avoids compulsory repeated full-space or primitive tensor references.

Fixed v1 numerical gates:
  frequency: 1e-4 cm-1
  strength: 1e-12 D2 + 1e-3 times the larger compared strength
  amplitude: 1e-9 D + 5e-4 times the larger compared amplitude norm
  original-SOP eigen-residual: 1e-5 cm-1
  minimum matched root/polyad overlap: 0.99
  source-operator projection: 1e-7 cm-1
  source-dipole projection: 1e-9 D

A candidate compressed MPO may generate a trial space even if its uniform
compression budget is unmet; it does not pass the final molecular gate.
Residuals against that candidate alone cannot certify an intensity.
Field-model uncertainty is kept separate from numerical convergence.
An accepted fixed-model numerical result is not an experimental certificate.

Runtime access
--------------
Resolve identifiers/aliases with matrix_core.load_keymaker_protocol_library.
These are owner APIs, like the existing composite-field protocols; no new
interactive menu or generic solver signature is invented. Protocol loading
and evidence inspection launch no calculations. Only the two approved
compute hosts execute numerical work. Declared pinned optional runtime
dependencies may be provisioned in task-isolated directories; project
dependency files and global environments are not changed.

Current fluoroethylene work
--------------------------
The native SOP and its PDVCI transfer have passed independent operator
checks. The Oracle tensor run currently generates variational trial states;
it has not yet passed the final source-operator and intensity gates. The
protocol must not be weakened to relabel this intermediate work as final.
