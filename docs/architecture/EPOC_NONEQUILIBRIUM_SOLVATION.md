# EPOC nonequilibrium solvation

## Model and functional

The implementation separates fast electronic polarization from the slow field
prepared on an identified initial state. It uses EPOC's existing spectral
conductor operator and dielectric scaling, with a **fixed cavity and Cartesian
frame**. Static/optical dielectrics and state identities are explicit inputs.

For negative conductor weights W, total charge-density moments m, and reference a:

```text
f0   = 1 - 1/epsilon_static
finf = 1 - 1/epsilon_optical
s_a  = (f0 - finf) W a
F_eq(m)      = 1/2 f0 m^T W m
F_neq(m | a) = 1/2 finf m^T W m + m^T s_a - 1/2 a^T s_a
lambda      = -1/2 (f0 - finf) (m-a)^T W (m-a)
```

Require 1 <= optical <= static, with finite optical and possibly infinite
static dielectric. Equal dielectrics remove the slow field; both one give
vacuum. The final term in F_neq is the preparation cost of the slow field.
It must be retained in absolute free energies. The identities
F_neq(a|a)=F_eq(a) and F_neq(m|a)-F_eq(m)=lambda>=0 follow algebraically;
they are also covered by the local numerical tests documented below.

Reaction coefficients c=finf W m+s_a give the positive-test-charge potential.
The electronic Fock contribution has the opposite sign. The derivative chain
rule is g=J^T c, H=J^T(finf W)J+sum_m c_m H_m.
`modal_derivatives` accepts full moment response. `site_derivatives` supplies
Cartesian E/G/H for **fixed charges**, not a relaxed electronic Hessian.
The cavity and slow reference remain fixed during all derivatives.

Physical separation and work bookkeeping follow the conductor-model setting
in [You et al., JCP 143, 204104 (2015)](https://www.asc.ohio-state.edu/herbert.44/reprints/JCP_143_204104.pdf).
The model inherits EPOC's conductor scaling; it does not claim equivalence to
all IEF-PCM partitions or describe time-dependent solvent relaxation.

## Fixed-site example

```python
import numpy as np
from matrix_epoc import CPCMConfinement, NonequilibriumCPCM
from matrix_trinity import ElectronicSolvationSample, vertical_solvation_transition

cavity = CPCMConfinement(np.zeros(3), np.full(3, 8.0), np.eye(3))
model = NonequilibriumCPCM.compile(
    cavity, static_dielectric=78.4, optical_dielectric=1.78,
)
xyz = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # bohr
s0 = model.site_source(xyz, [-0.2, 0.2], state_id="S0", source_id="demo:S0")
s1 = model.site_source(xyz, [-0.4, 0.4], state_id="S1", source_id="demo:S1")
slow0 = model.freeze(s0)
ground = ElectronicSolvationSample(s0, 0.0, "vacuum_expectation", "provided_density")
excited = ElectronicSolvationSample(s1, 0.15, "vacuum_expectation", "provided_density")
absorption = vertical_solvation_transition(model, slow0, ground, excited, process="absorption")
slow1 = model.freeze(s1)  # independently prepare the emitting state
emission = vertical_solvation_transition(model, slow1, excited, ground, process="emission")
restored = model.restore_frozen(slow0.to_record())
```

Illustrative site charges/constants are not a qualified molecular benchmark.
Frozen records use matrix.epoc.reaction_field.v1 with
kind=frozen_slow_polarization, version 1 and SHA-256. Restoration verifies the
record digest, operator/cavity, dielectrics and reconstructed energy terms.

## APOC densities and AO reaction operator

`ApocSolvationIntegrals.bind(model, state, integrals, provenance=...)` binds
backend-supplied real symmetric modal operators to an APOC geometry/AO space:

```text
I[m,mu,nu] = integral chi_mu(r) u_m(r) chi_nu(r) dr
m_m       = sum_A Z_eff[A] u_m(R_A) - Tr(D I_m)
```

The integral provider evaluates the same modal polynomials/order/frame as
model.conductor.modal_values, with consistent AO normalization. Binding checks
dimensions and symmetry, not integral accuracy. A provenance label is required.

```python
from matrix_apoc import ApocSolvationIntegrals, apoc_solvation_source, solvation_fock_ao

# state is an APOC ElectronicState; the QM owner supplies ao_mode_integrals.
operators = ApocSolvationIntegrals.bind(
    model, state, ao_mode_integrals, provenance="QM-owner:integral-artifact-sha256",
)
source0 = apoc_solvation_source(model, state, operators)
source1 = apoc_solvation_source(model, state, operators, excited_state_id=1)
slow = model.freeze(source0)
reaction_fock = solvation_fock_ao(model, source1, slow, operators)
```

Ground densities sum restricted or alpha/beta channels. Excited sources require
an identified **difference density** added to the ground density. Transition
densities never substitute diagonal state densities. Molecular charge is
checked with Tr(D S); ECP states require explicit effective nuclear charges.
Geometry/AO changes require new bound integrals. The source digest includes
density, integral tensor, nuclear charges, AO frame and provenance. The
integral/electronic backend must independently check density containment,
especially for diffuse states extending outside the cavity.

## SATI bookkeeping and potential callback

ElectronicSolvationSample requires an energy convention:

- vacuum_expectation: vacuum Hamiltonian expectation plus nuclear repulsion
  for the supplied density, even if that density was relaxed in solvent;
- equilibrium_free_energy: that expectation plus exactly EPOC's static
  electrostatic F_eq, removed before adding F_neq.

An embedded SCF total energy containing uncorrected reaction-potential work
meets neither convention. Density regime is explicitly provided_density or
caller-certified state_specific_scf. The interface does not run/certify SCF.

Vertical transitions require the initial source to equal the frozen reference
and both states to have the same geometry. Absorption uses final minus initial
free energy; emission uses initial minus final. A Stokes shift requires two
independent ground/emitting-state preparations. A 0-0 gap requires equilibrated
surfaces and vibrational corrections.

NonequilibriumCartesianEnergy(model, frozen, sample_provider, state_id) is an
angstrom-to-hartree callback for NativeCartesianModalPotential. Each provider
call returns a sample in the requested state/geometry. Convert angstrom to bohr
with matrix_chem.BOHR_TO_ANGSTROM: the callback checks that exact fingerprint.
All grid points share one prepared slow field. No polynomial or tail is added.

## Qualification status

Implemented: functional, prepared-reference records, reaction potential,
modal chain rule, fixed-site analytic E/G/H, APOC density/Fock bridge, SATI
vertical gaps and Cartesian callback.

Local numerical and functional qualification passed **122 tests**, including
37 new feature cases. Coverage includes dielectric/vacuum limits, the independent
central-charge Born limit, preparation identity, positive reorganization energy,
independent finite differences on spherical/triaxial cavities, modal density
response, synthetic AO contractions and diagonal/off-diagonal Fock signs,
invalid records, and the absorption/emission cycle. See the
[qualification report](../reports/nonequilibrium_solvation_20261023/README.md).

This qualifies the implemented library contracts and local numerical derivatives.
It does not qualify a real molecular solvent spectrum or an external SCF backend;
those require independent electronic-structure benchmarks.

QM owners still supply AO modal integrals and perform any requested
state-specific SCF with consistent work correction. These library interfaces
do not qualify QM backends, approved KEYMAKER protocols or remote installations.
No CLI is introduced.

## Installed KEYMAKER solvent SCF protocol

The subsequent [KEYMAKER protocol](../protocols/epoc-ellipsoidal-solvent-scf.md)
adds a method-independent electronic-owner iteration contract and an installed
PySCF RHF/RKS ground-state JSON adapter with explicit method/basis/XC selection.
The earlier qualification status above describes the original functional and
interfaces. Real RHF/6-31G and B3LYP/6-31G ground-state solvent relaxation has now
been checked through KEYMAKER. General excited-state backend adapters remain
separate from the small symmetry-resolved FCI reference calculation.
