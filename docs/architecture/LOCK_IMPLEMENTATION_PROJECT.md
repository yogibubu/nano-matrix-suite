# LOCK implementation project

## Objective

LOCK is the native MATRIX engine for rotational spectroscopy and for coupling
one to four ESALC large-amplitude coordinates to overall rotation. Historical
rotor text files remain available through a compatibility adapter.

## Component ownership

| Component | Owner | Contract |
| --- | --- | --- |
| ESALC grid acquisition, Cartesian alignment and molecular metric | LOCK | `build_lock_surface_from_esalc_scan` |
| DVR potential, `F`, `rho`, `R`, dipole, Watson distortion, spin tensors and geometric scalar | TRINITY to LOCK | `matrix.lock.lam_rotation_surface.v5` |
| Watson A/S rigid rotor and quartic/sextic distortion | LOCK | `native_rotor.py` |
| Contracted torsion/LAM–rotation Hamiltonian and assignments | LOCK | `lam_rotation.py` |
| Rotor text input and CSV line lists | LOCK input interface | `lock_input.py` |

## Implemented baseline

1. Native, cached NumPy angular-momentum, Watson Hamiltonian and dipole
   operators without mutable globals or pandas at the kernel boundary.
2. One-dimensional periodic torsion and confined inversion/puckering DVR.
3. Two-coordinate direct-product DVR with pointwise full `F`, `rho` and `R`
   tensors, including mixed-coordinate kinetic terms.
4. Low-energy LAM contraction followed by independent Hermitian blocks for
   each requested `J`.
5. Optional Watson A/S quartic and sextic centrifugal distortion, either read
   as equilibrium constants from a normalized rotational `xyzin` or supplied
   point by point on the LAM grid.
6. ESALC scan conversion from trajectory plus energy surface, with
   mass-weighted Kabsch alignment, Schur metric reduction and a versioned NPZ
   hand-off.
7. `matrix lock` public command, with ESALC naming throughout its scan options.
8. A C++17 block-assembly kernel selected through the shared MATRIX native
   backend policy, with the NumPy implementation retained for parity checks.
9. Shared compiled LAPACK diagonalization through `matrix-numerics`, including
   partial low-spectrum diagonalization controlled by `--levels-per-j`.
10. Matrix-free ARPACK application for large primitive and contracted blocks,
    including two-coordinate LAM surfaces.
11. Torsional symmetry sectors, per-sector state indices, nuclear-spin weights
    and finite-temperature line intensities.
12. Native production commands `matrix lock rotor-spectrum` and
    `matrix lock lam-rotation`; the historical engine remains accessible only
    as an explicit numerical reference API.
13. Coordinate-dependent dipole surfaces, including LAM symmetry-changing
    transition moments, and coordinate-dependent quartic/sextic Watson terms.
14. Field-free `F`-blocked spin/hyperfine levels with arbitrary nuclear-spin
    coupling paths, multinuclear quadrupole tensors, case-(b) electron spin,
    Fermi contact and isotropic electron/nuclear spin rotation.
15. Compiled spin/hyperfine block assembly, versioned model/result artifacts
    and the public `matrix lock spin-hyperfine` command.
16. A common factorized operator registry with dense and matrix-free actions
    and exact Hellmann--Feynman derivatives.
17. Adaptive dense, partial, Lanczos and shift-invert diagonalization with
    warm starts, residual certification and deterministic block parallelism.
18. J,K-dependent multi-LAM contraction plans that retain every active product
    symmetry sector.
19. Robust RAM36 fitting with correlated theoretical priors, blind validation,
    problem fingerprints and atomic restart checkpoints.
20. Fully vectorial Stark/Zeeman fields with all-M_F mixing and polarized
    intensities.
21. Native CALPGM identifier decoding and Hermitian rotational projection
    construction, exposed by `matrix lock inspect-calpgm`.
22. Geometry-certified completion of finite permutation--inversion groups on
    LAM grids, including noncommuting generators, multidimensional irreps and
    isotope-derived nuclear-spin statistical weights. No molecular group name
    or character table is an input to this path.

## Public workflow

The user-facing installation, command and artifact reference is
`docs/manuals/LOCK_USER_GUIDE.md`.

Acquire a periodic torsional surface:

```text
matrix lock tunneling esalc-scan \
  --oracle-xyzin molecule.xyzin \
  --esalc-coordinate torsion \
  --boundary periodic \
  --outdir lock-scan
```

Solve coupled levels, add existing centrifugal distortion and write lines:

```text
matrix lock lam-rotation lock-scan/lock_lam_rotation_surface.npz \
  --rotational-xyzin molecule.xyzin \
  --j-max 10 --lam-states 24 --levels-per-j 128 \
  --dipole 1.0 0.0 0.0 \
  --out lock-levels.json --lines lock-lines.csv
```

Run the complete artifact workflow from an existing TRINITY surface:

```text
matrix lock workflow lock-scan/lock_lam_rotation_surface.npz \
  --outdir lock-run --j-max 10 --lam-states 24 \
  --dipole 1.0 0.0 0.0 --temperature-k 4
```

An ESALC acquisition can continue directly through the same workflow by adding
`--solve-lock`, `--lock-dipole` and the desired `--lock-*` bounds to
`matrix lock tunneling esalc-scan`. The reproducible methyl and VSPF examples
are generated together with:

```text
python tools/examples/run_lock_zenodo_workflows.py --outdir lock-examples
```

For inversion or puckering paths the acquisition command uses
`--boundary nonperiodic`. Two `--esalc-coordinate` arguments select a coupled
two-dimensional surface.

## Qualification

The native Hamiltonian was compared with all six archived models from
DOI `10.5281/zenodo.23365308`: methyl and VSPF with `P`, `P+F_r` and
`P+F_rel`. The maximum absolute discrepancy among the first 20 relative levels
for `J=0,1` is `7.36e-7 MHz`. The detailed machine-readable record is
`docs/reports/lock_rotational_tunneling_validation_20261015.json`.
The performance record for the compiled assembly and partial diagonalization is
`docs/reports/lock_native_performance_20261015.json`.
The six-model frequency, line-strength and intensity certification through
`J=2` is recorded in
`docs/reports/lock_zenodo_intensity_validation_20261015.json`. Its largest
frequency discrepancy is below `8.4e-7 MHz`; significant line strengths and
intensities above `1e-9` agree within `1.5e-5` relative error. All archived
transition frequencies remain included in the coverage and frequency checks.

The compact golden input is stored at
`tests/fixtures/lock/zenodo_23365308_reference.json`. It records the source DOI,
source SHA-256 values, reduced Fourier surfaces and paper-engine observables.
Reproduce the certification without downloads or temporary files with:

```text
python tools/validation/validate_lock_zenodo.py \
  --out docs/reports/lock_zenodo_intensity_validation_20261015.json
```

## Surface artifact

Schema `matrix.lock.lam_rotation_surface.v5` retains the earlier optional arrays
`quartic_distortion_MHz[...,5]` and `sextic_distortion_MHz[...,7]`, plus
`distortion_reduction` (`A` or `S`). `dipole_au[...,3]` stores a full
coordinate-dependent body-fixed dipole surface. Version 4 adds
`lam_quartic_kinetic_MHz`, `p2_rotational_metric_MHz`, and
`p_rotational_cubic_MHz` for the $p_\mu^4$, $p_\mu^2J_aJ_b$, and
$p_\mu J_aJ^2$ operator families. Version 5 also accepts
`p_rotational_anticommutator_MHz[...,dimension,3,3]` for the independent
$p_\mu\{J_a^2,J_b\}/2$ family. It retains named spin tensor surfaces with
shape `grid_shape + (6,)` for LAM contraction. Readers remain
compatible with v1 through v3 artifacts.
The complete surface, level, line-list and workflow contracts are indexed by
`docs/schemas/matrix.lock.artifacts.v1.json`.

## Native packaging

Building or installing `matrix-rovib` compiles the required C++17
`matrix_rovib._lock_native` extension automatically through `setup.py`. The
main CI asserts that this extension loads and runs the LOCK qualification on
both Linux and macOS. A source-tree Python fallback remains available for
unsupported development platforms.

## Spin and hyperfine increment

LOCK now supports arbitrary numbers of quadrupolar nuclei, electron spin,
anisotropic spin-rotation, zero-field splitting, electron-nuclear dipolar and
nuclear spin-spin terms. Mixed hyperfine intensities and DVR/LAM tensor
contraction use the same spin-free contracted, symmetry-blocked variational
Hamiltonian and generic angular-momentum coupling tree. Its numerical
architecture, interaction sequence, performance policy and
qualification gates are defined in
`docs/architecture/LOCK_SPIN_HYPERFINE_DESIGN.md`.
