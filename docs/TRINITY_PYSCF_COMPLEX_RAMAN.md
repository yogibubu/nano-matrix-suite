# Complex Raman response with PySCF and TRINITY

PySCF supplies the restricted electronic response matrices and electric dipole
integrals. TRINITY evaluates its existing damped response, retaining both
frequency branches, and exports full complex tensors for its SERS and
anharmonic Raman readers. MOUSE supplies the alternative calibrated xTB response
in the multilevel workflow. No development-only electronic program is required.

## Existing routines reused

- `matrix_pyscf.resident` / `reference_replay`: acquisition and reuse of electronic
  references. The optical adapter accepts an already converged PySCF object;
  it does not start SCF, change coordinates or alter electronic parameters.
- `matrix_trinity.optical_potential.restricted_optical_response`: the existing
  restricted damped A/B response, including the closed-shell spin factor.
- `matrix_link.sers_response.read_link_raman_response`: complex central Raman
  differences, consumed by the existing TRINITY SERS workflow.
- `matrix_trinity.anharmonic_sers`: existing complex property-surface derivatives
  and anharmonic transition tensors.

The missing operation supplied here is extraction of PySCF's complete
occupied/virtual response space and its conversion to those interchange formats.

## Use an existing reference

Install the optional `matrix-trinity[pyscf]` dependencies. With `mf` an already
converged PySCF RHF/RKS object:

```python
import json
from matrix_trinity.pyscf_response import PySCFComplexPolarizability

response = PySCFComplexPolarizability(mf, approximation="tda")
record = response.record(laser_nm=514.5, damping_hartree=0.0037)
with open("complex_polarizability.json", "w") as stream:
    json.dump(record, stream, indent=2)
```

`tensor()` returns a complex 3 x 3 array in bohr^3. `record()` stores real and
imaginary parts on the last axis, together with the PySCF version, approximation,
functional, basis, ECP, coordinates and origin. `approximation="full"` retains
the B block. TDA is the default for the metal comparisons. The time convention
is exp(-i omega t); damping is a positive half-width in hartree. This is the
absorptive imaginary part at a **real optical frequency**, not alpha(i xi).

Only real, closed-shell, integer-occupation restricted references are supported.
The adapter never drops negative roots or clips absorption. A converged SCF
reference still requires the appropriate physical stability qualification.
The dense response has a default limit of 2000 occupied/virtual excitations,
checked before matrix construction; this limit can be set explicitly. This
adapter does not implement a matrix-free response solver for larger systems.

## Reuse a saved PySCF response space

The public `PySCFComplexPolarizability.from_response_blocks` constructor accepts
square A/B matrices in hartree and electric dipoles with shape
`(Cartesian component, excitation)` in atomic units. It preserves the given
selection and order and does not rebuild integrals or orbitals:

```python
import numpy as np

with np.load("response-matrices.npz") as saved:
    a = 0.5 * (saved["plus"] + saved["minus"])
    dipole_x = saved["dipole"][None, :]
response = PySCFComplexPolarizability.from_response_blocks(
    a, dipole_x, components=("x",), approximation="tda",
    max_excitations=a.shape[0],
    metadata={"backend": "pyscf",
              "reference_space": "archived x dipole sector, orbital gaps <=80 eV"},
)
alpha_xx = response.tensor(laser_nm=514.5, damping_hartree=0.0037)[0, 0]
```

This example addresses the previously saved tetrahedral metal-cluster sector.
One Cartesian component equals the isotropic response only when the molecular
symmetry establishes that equivalence. A single-component input returns a 1x1
response and cannot be exported as a complete Cartesian Raman tensor. For the
full tensor, provide all three electric-dipole components in their common
excitation basis and identify the complete source model in `metadata`.
The saved A/B matrices and dipoles must retain the same orbital gauge; do not
replace only the dipoles after regenerating degenerate orbitals.

The default dense limit still applies and can be set explicitly for a qualified
remote calculation. `approximation="full"` requires the saved B matrix.

## Harmonic and anharmonic Raman

For each supplied positive and negative normal displacement, construct a record
using the same electronic model, origin, frequency and damping. Pass the records
to `link_raman_displacements`:

```python
from matrix_trinity.pyscf_response import link_raman_displacements

payload = link_raman_displacements([
    dict(mode=1, shift_cm=1000.0, step_angstrom_sqrt_amu=0.01,
         minus=minus_record, plus=plus_record),
], laser_nm=514.5, damping_hartree=0.0037)
```

Write this dictionary to JSON and supply it as the existing `link_response`
input to TRINITY SERS. The exporter converts bohr^3 to angstrom^3 exactly once;
the existing reader performs the signed central difference. All points must
remain in the same Cartesian frame, without independently reorienting displaced
structures. Supplied normal-coordinate normalization is retained.

For the anharmonic property surface, `anharmonic_raman_samples` returns the
`polarizability` block of `matrix.trinity.complex_raman_surface.v1`, from records
at integer normal-mode offsets and an explicit dimensionless step. Supply the
existing force field, frequencies, coordinate definition, laser and damping in
the enclosing document. Existing TRINITY routines differentiate the real and
imaginary components together. This interface does not acquire electronic
displacements, recompute force fields, or bypass derivative qualification.

## Verification

`tests/test_pyscf_complex_response.py` exercises synthetic PySCF-shaped references,
independent spectral and full-response identities, spin normalization, frequency
branches, tensor covariance, unit conversion, Raman interchange and rejected
inconsistent inputs. These tests require no electronic calculations and do not
constitute a molecular cross-program benchmark.

The saved-space entry point has additionally been checked on Oracle against
both fixed Ag20 and Au20 reference records. The relative spectral errors are
below 8e-14 and the relative polarizability errors at 514.5 nm are below 1.5e-9.
The tiny polarizability residual reflects the existing rounded photon-energy
conversion. All source fingerprints remained unchanged. The scope and
machine-readable results are in `benchmarks/pyscf_metal_interface_20261224`;
this validates the archived-space route rather than a new SCF/get_ab benchmark.

PySCF API references:
https://pyscf.org/user/tddft.html and
https://pyscf.org/_modules/pyscf/tdscf/rhf.html (`get_ab`).
