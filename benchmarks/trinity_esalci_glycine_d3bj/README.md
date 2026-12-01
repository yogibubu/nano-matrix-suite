# Glycine I: ESALC-I and ESALC-C at B3LYP-D3BJ/6-31G*

The final glycine-I quartic analysis uses the $C_1$-limit reference
Hessian for the nine out-of-plane single-mode stencils. The original
`comparison.json` is the uncorrected acquisition record;
`comparison_c1_corrected.json` is the corrected full-field spectrum.
`quartic_reference_branch_c1_check.py` reconstructs the limit from
the saved electronic points and checks quartic reciprocity for all
nine affected modes, as well as the mode-10 two-state polyad. Run it
from the repository root with `PYTHONPATH=.`. The corresponding
machine-readable result is `mode10_c1_audit.json`. The composite
calculation in `literature_harmonic_transfer.json` yields 1360.657
cm^-1 for literature mode 10, versus the 1340 cm^-1 compiled band;
its IR transition moment has not been recomputed at composite level.

`reference/reference.gjf` optimizes neutral glycine conformer I and computes
its analytic Cartesian Hessian and dipole Jacobian with G16.C02.
The starting structure is
`data/lcb26/geometries/PCS2/glycine_Ip.xyz`; the electronic model and
optimized geometry are new and are not inherited from PCS2.

`python -m benchmarks.trinity_esalci_glycine_d3bj.compare --metric-only`
checks the rank-24 frozen bond/angle/dihedral chart and analytic SMITH B prime.
Without the flag, the script acquires single-mode Hessian and dipole-Jacobian
stencils at `h = 0.16`, solves the connected Fermi polyads, and reports all
24 fundamentals in both coordinate representations. The complete
rotation-vibration metric uses geometry-only points at `h_g = 0.02` to obtain
equilibrium and ground-state rotational constants, DeltaVib, and the quartic
centrifugal-distortion tensor. Electronic points and sparse per-mode
contributions are cached. `--cache-only` refuses any missing electronic point.

The output is `comparison.json`; its method, step, reference energy,
electronic-point counts, harmonic identity check, vibrational bands, and
rovibrational constants are retained together. Execute from the monorepo root
with the package source paths on `PYTHONPATH` and `gdv`/`formchk` available.

The low carboxyl torsion is analyzed separately in `torsion_relaxed.py`.
An Eckart-projected rotor-overlap screen selects harmonic mode 1 as the only
strictly one-dimensional low-frequency torsion. The script constrains the
O(2)-C(1)-C(5)-N(8) dihedral, relaxes all other coordinates on ORACLE, and
solves a periodic Fourier DVR with the path-dependent inverse inertia and
geometric kinetic term. Its default 64-point grid reuses the 32-point scan.
QM acquisition requires `--acquire` and is refused off ORACLE; the default
reruns only the saved analysis. The first transition is 68.991 cm^-1 with
intrinsic IR intensity 4.299 km/mol. The 32-to-64-point changes are
0.041 cm^-1 and 0.034 km/mol. `torsion_dvr_relaxed.json` retains the full
grid, other torsion overlaps, and ESALC-I/C cubic coupling diagnostics.
The 24-mode PT2D baseline in `comparison.json` is preserved separately:
the one-dimensional DVR does not yet reintroduce coupling to its other modes.
`chart_dvr_assessment.py` applies the versioned large-amplitude branch of
TRINITY's coordinate-chart consistency protocol to these saved glycine-I
data. It verifies the corrected harmonic reference, DVR grid convergence,
path-mode overlap, and the ESALC-I/ESALC-C intermode coupling norms, without
requiring I/C VPT2 equality for the torsion. The machine-readable report is
`manuscripts/TRINITY-coupled-oscillators/data/glycine_torsion/chart_dvr_assessment.json`.

`torsion_other_fundamentals.py` uses only the saved 33 path Hessians to
follow all 23 constrained transverse modes and solve their separate
one-quantum adiabatic rotor sectors. Run it with `--output
benchmarks/trinity_esalci_glycine_d3bj/torsion_other_fundamentals.json`.
The result records the local harmonic frequency, adiabatic sector
frequency, 32/64-grid check, and overlap with each parent normal mode.
Five parent assignments have overlap below 0.95 and are marked
ambiguous. The independent PT2D frequencies remain in `comparison.json`;
the two frequency sets are not combined.
