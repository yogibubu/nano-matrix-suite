# KEYMAKER: TDA-DFT and TD-DFT in the EPOC ellipsoid

Protocol: **epoc-ellipsoidal-solvent-td-dft.v1**.
Status: **approved — local numerical qualification passed**.
Dependency: epoc-ellipsoidal-solvent-scf.v1.

## Explicit response models

- **TDA-DFT**: the Hermitian A problem, without Y amplitudes.
- **TD-DFT**: the full coupled X/Y response problem. The adapter explicitly
  instantiates PySCF's full TDDFT solver; no automatic TDA substitution.

Both are closed-shell singlet linear-response vertical absorption calculations,
with an explicitly selected DFT functional and Gaussian basis. Neither requires
FCI. Ground RKS and the static continuum field are equilibrated first. The
initial slow field stays frozen; only optical polarization responds to the
transition. The optical dielectric is an explicit request input, with no
hardcoded water constant.

This is **nonequilibrium linear response**, not self-consistent relaxation of an
excited diagonal density. State-specific excited relaxation remains the
separate electronic-owner path in iterate_solvation. Transition densities are
never passed as excited-state diagonal densities.

The fast electronic kernel is

```text
dV_e[dD] = f_opt sum_m W_m I_m Tr(I_m dD)
f_opt = 1 - 1/epsilon_optical
```

It is added to the existing gas-phase HF/XC response kernel on the already
polarized ground-state orbitals. The static continuum contribution is not
added to the response a second time. This is a response calculation, not an
empirical shift of vacuum excitation energies.

The LR and TDA equations are described in
[PySCF's TDDFT documentation](https://pyscf.org/user/tddft.html). The separation
of static and optical response follows the
[documented nonequilibrium solvent policy](https://pyscf.org/user/solvent.html),
with EPOC's native fixed-cavity spectral kernel replacing PySCF PCM.

## Request example

```json
{
  "schema": "matrix.epoc.solvent_td_request.v1",
  "backend": "pyscf",
  "response_model": "TDA-DFT",
  "basis": "6-31g",
  "xc": "b3lyp",
  "nstates": 3,
  "molecule": {
    "atoms": [["F", [0, 0, -0.4585]], ["H", [0, 0, 0.4585]]],
    "unit": "angstrom", "charge": 0, "spin": 0
  },
  "cavity": {
    "center_bohr": [0, 0, 0], "semiaxes_bohr": [10, 8, 6],
    "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  },
  "dielectrics": {"static": 78.4, "optical": 1.8},
  "output_directory": "tda-solvent"
}
```

Select response_model TD-DFT for the full response solver. The request supports
one to six singlet roots and at most 80 AOs within the one-process/one-thread,
1 GB envelope, PySCF max_memory 512 MB. The spectral AO adapter remains degree
two, with fixed molecular/cavity geometry. Nonlocal-correlation functionals
require a separately qualified response adapter and are rejected here.

## KEYMAKER route and gates

Both choices are emitted in the unique installed KEYMAKER library under
prediction_assignment / epoc.solvent_td, distinguished by the exact
response_model option. The CLI flag is --epoc-solvent-td REQUEST_JSON.

The CLI executes the approved owner route only under explicit calculation
authorization. Both native response solvers have passed local numerical
qualification. The existing approved RHF/RKS ground-state route is unchanged.

The completed local qualification covers:

- static ground SCF/solvent fixed point and polarization-work bookkeeping;
- optical-kernel derivative sign, batching and dielectric limits;
- independent response-matrix comparisons for both the TDA and full X/Y paths;
- positive converged roots, finite oscillator strengths and X/Y metric norms;
- distinct TDA/full-TD selection without fallback;
- AO-frame, cavity, root provenance and ground-density containment;
- explicit launch authorization and rejection of unsupported requests.

The output includes excitation energies, oscillator strengths, X/Y amplitudes,
spin-summed AO transition densities, ground-state slow-field fingerprints and
an explicitly false excited_state_density_relaxed flag. These are single-point
root labels. Following a state along a geometry path requires APOC state or
subspace matching, especially near degeneracies. A returned positive root set
does not by itself certify global stability or spectral completeness.

[Numerical qualification](../reports/epoc_tda_tddft_validation_20261023/README.md)
passed 143 selected regression tests, six small molecular cases (B3LYP/PBE,
TDA/full TD and vacuum controls) and two actual KEYMAKER CLI launches. The
independent optical A/B assembly and dense eigenvalue comparison agree within
4e-13 hartree for these cases. This qualifies the implemented LR coupling and
contracts; it does not establish molecular spectral accuracy, spectral/cavity
convergence, global stability, or general excited-state density relaxation.
The earlier FCI reference is not used as evidence for TDA/TD-DFT.
