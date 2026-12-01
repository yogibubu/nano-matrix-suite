# KEYMAKER: ellipsoidal solvent SCF, version 1

Protocol ID: **epoc-ellipsoidal-solvent-scf.v1**.
Calculation class: **solvation.state_specific_scf.v1**.
Route: **prediction_assignment / epoc.solvent_scf**.
Owner: **matrix_epoc.solvent_scf_protocol.run_ellipsoidal_scf_protocol**.

This protocol is installed in KEYMAKER's unique frozen protocol library, with
manifest/catalog/atlas SHA-256 checks. It converges the electronic density and
continuum reaction field; method and Gaussian basis are explicit inputs.
**FCI is not required, imposed, or silently substituted.**

## Implemented capability matrix

| Path | Levels/bases | State treatment |
|---|---|---|
| KEYMAKER JSON adapter | PySCF RHF, or RKS with explicit XC functional; any PySCF Gaussian basis within the resource/preflight gates | Closed-shell equilibrium ground state |
| Electronic-owner callback `iterate_solvation` | Owner-selected electronic level and AO basis | Equilibrium or fixed-slow-field state-specific relaxation; excited owners must certify state continuity |
| Separate small reference calculation | HF molecule, FCI/STO-3G | Symmetry-resolved singlet A1/B1 reference for absorption and emission, not the required production method |

The installed JSON adapter does not currently execute excited-state TDDFT,
EOM-CC or other external electronic owners. Requesting such combinations fails
explicitly; returning a transition density does not satisfy the state-density
contract. A new adapter must supply a converged total state density, compatible
AO frame, vacuum Hamiltonian expectation and excited-state continuity evidence.
No method/basis accuracy claim is inferred from accepting the request.

## Example request: B3LYP/6-31G

```json
{
  "schema": "matrix.epoc.solvent_scf_request.v1",
  "backend": "pyscf",
  "electronic_method": "RKS",
  "xc": "b3lyp",
  "basis": "6-31g",
  "mode": "equilibrium_ground_state",
  "molecule": {
    "atoms": [["F", [0, 0, -0.4585]], ["H", [0, 0, 0.4585]]],
    "unit": "angstrom",
    "charge": 0,
    "spin": 0
  },
  "cavity": {
    "center_bohr": [0, 0, 0],
    "semiaxes_bohr": [10, 8, 6],
    "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  },
  "dielectrics": {"static": 78.4, "optical": 1.8},
  "output_directory": "b3lyp-solvent"
}
```

Use electronic_method RHF and omit xc for Hartree–Fock. RKS requires an explicit
functional. Basis names are passed to PySCF; no basis is silently replaced.
The molecule can change, within the closed-shell and resource gates. The cavity
is user-declared, fixed, and must contain the nuclei and adequately contain the
electron density. No implicit solvent-name-to-dielectric conversion is made.

The installed adapter uses spectral degree two and analytic Gaussian AO moments,
including translated/rotated cavity frames. It does not optimize molecular
geometry, ellipsoid shape or nuclear coordinates. Raising spectral degree
requires a separately qualified AO integral adapter.

## Launch and artifacts

Install the EPOC solvent-scf extra (PySCF, APOC, threadpoolctl).
With the existing KEYMAKER calculation authorization bundle set:

```sh
keymaker --epoc-solvent-scf request.json
```

The owner constructs/checks the exact request plan before any SCF launch.
Existing output directories are rejected. Limits: one process, one thread,
1 GB job envelope, PySCF max_memory 512 MB, at most 80 AOs, 80 inner electronic
iterations and 240 outer response iterations. The bundle must authorize the
calculation resources and remain valid for its original input. This request
never grants itself authorization or submits remote jobs.

Output result.json uses matrix.epoc.solvent_scf_result.v1 and includes method,
basis, XC, convergence history, independent final residual, energy-work check,
containment audit and launch/reference fingerprints. frozen_ground.json uses
EPOC's prepared slow-field reaction-field contract. A result is accepted only
after every owner gate passes; failure is returned as a nonzero KEYMAKER exit.

## Numerical and scientific gates

- Converged inner electronic calculation at every fixed reaction operator.
- Maximum AO density change <1e-9 and free-energy change <1e-11 hartree.
- Separate, unmixed final fixed-point reevaluation: density residual <1e-9
  and vacuum-expectation difference <1e-10 hartree.
- Independently recomputed vacuum expectation error <1e-10 hartree.
- Electron-count/AO ordering/geometry/cavity consistency from APOC/EPOC.
- Independent level-4 density quadrature: outside-cavity electrons <1e-5.
- Density mixing 0.6, unchanged convergence thresholds on nonconvergence.
- For an excited owner: unchanged electronic-state identity, explicit continuity
  certificate and overlap >=0.9; no unrestricted root-index following.
- For a vertical transition: preserve the initial state's slow polarization,
  relax only the fast component and prepare emission independently on its
  emitting state.

Remove the embedded electronic work before adding polarization free energy:

```text
E_free = E_embedded - Tr(D V_reaction) + F_solvation
```

F_solvation includes the slow-field preparation cost. The generic callback
returns the vacuum expectation already corrected for this electronic work;
it must not pass an embedded total energy under the vacuum convention.

## Qualification evidence

- [Library numerical validation: 122 tests](../reports/nonequilibrium_solvation_20261023/README.md).
- [Small FCI provided-density reference](../reports/nonequilibrium_hf_small_20261023/README.md).
- [Ellipsoidal RHF and FCI self-consistent reference](../reports/nonequilibrium_hf_ellipsoid_scf_20261023/README.md).
- [KEYMAKER CLI validation with RHF/6-31G and B3LYP/6-31G](../reports/epoc_keymaker_protocol_20261023/README.md).

Approval covers these implementations/contracts and gates. It does not certify
all electronic levels, solvents, bases, spectral truncations, density leakage
or excited-state adapters as quantitatively accurate. Lamé normalization
roundoff warnings are retained in calculation logs; spectral/normalization
accuracy needs independent qualification for other geometries and truncations.

## TDA-DFT and full TD-DFT provision

The separate [TDA/TD-DFT protocol](epoc-ellipsoidal-solvent-td-dft.md) now declares
both nonequilibrium LR absorption routes, with a native optical-response adapter.
It has passed local numerical qualification and retains explicit capability
gates separate from this ground-state protocol. LR response is kept distinct from state-specific
excited-state density relaxation.
