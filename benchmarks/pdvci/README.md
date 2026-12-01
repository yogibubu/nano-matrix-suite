# PDVCI: common-Hamiltonian validation

The experimental `matrix-pdvci` package implements a selected vibrational space
with second-order residual energy and property dressing. It reuses ORACLE,
SMITH and TRINITY data. Molecular symmetry is not redetected.

## Reproduce

Run from the monorepo root with Python 3.11+, NumPy, SciPy and Numba. The
MPS comparison additionally requires quimb. The recorded environment uses
Python 3.13, NumPy 2.5.4, SciPy 1.18.1 and quimb 1.15.0.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/pdvci/molecular/h2co_accuracy_cost.py
OPENBLAS_NUM_THREADS=1 python benchmarks/pdvci/molecular/compare_glycine_dvr.py
OPENBLAS_NUM_THREADS=1 python benchmarks/pdvci/molecular/compare_molpro.py
python benchmarks/pdvci/molecular/report_molpro.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=packages/matrix-pdvci/src python benchmarks/pdvci/compare_contracted.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=packages/matrix-pdvci/src python benchmarks/pdvci/scaling_comparison.py --min-modes 3 --max-modes 5
```

The molecular scripts bootstrap existing source-tree dependencies. Tests using
SMITH need its source package and dependencies available:

```sh
OPENBLAS_NUM_THREADS=1 python - <<'PY'
import sys
sys.path.insert(0, 'benchmarks/pdvci/molecular')
import bootstrap
import pytest
raise SystemExit(pytest.main(['-q', 'tests/test_matrix_pdvci.py']))
PY
```

## Selection and symmetry

H0 contains the complete selected block and the diagonal external block.
Denominators use requested selected-root energies. The guard promotes an
external state when its first- or second-order amplitude relative to a
requested root exceeds 0.25. Near degeneracies between irrelevant high states
do not generate recursive promotion. Already selected degenerate partners
remain together. Unrequested selected-root paths remain in the second-order
property transform and in candidate deletion scores.

`ProductSymmetry.from_smith_irreps` consumes saved mode irreps and calls SMITH's
character tables. This adapter supports real one-dimensional irreps; a
multidimensional non-Abelian irrep requires an adapted configuration basis.
Supply saved characters of individual DVR functions directly. Properties can
connect different allowed sectors, including hot transitions.

`molecular/h2co_symmetry.py` reads historical mode labels from the accompanying
TRINITY reference using `matrix_gaussian`. The printed frequencies check order
only. Numerical force and dipole derivatives come from the precise saved field.
The source hash and projection residuals are recorded. Projection is limited to
an explicit acquisition-noise tolerance; larger forbidden entries are rejected.

## Current molecular results

### H2CO, ESALC-C with Eckart metric

`molecular/h2co_accuracy_cost.json` compares twelve roots and all upward lines
in an identical 3003-state Hamiltonian (total occupation <=8). The archived
B3LYP/6-31G(d) potential and dipole use the single-mode stencil at h=0.16;
G' and G'' are retained. No new molecular QM points were acquired.

Acceptance: all band errors <=0.1 cm-1; relative intrinsic IR errors <=0.1%
when the reference line is at least 1 km/mol; weaker lines use <=0.01 km/mol.

| Selected | Time (s) | Max band error (cm-1) | Max significant IR error | Max weak IR error (km/mol) | Pass |
|---:|---:|---:|---:|---:|---|
| 480 | 11.49 | 0.25193 | 0.6036% | 0.00453 | no |
| 842 | 13.79 | 0.05604 | 0.1252% | 0.00068 | no |
| 1236 | 18.88 | 0.00904 | 0.0576% | 0.00026 | yes |

The passing settings are energy score 0.003 cm-1, wavefunction weight 1e-6,
property-strength score 3e-8 au. These are measured selection controls, not
universal error bounds. One configuration is promoted by the resonance guard.
Full VCI takes 9.50 s assembly plus 1.29 s solution/properties; selected timings
include assembly and selection. PDVCI compresses this problem but is not yet
faster than full VCI at this size. This is finite-basis solver validation, not a
claim that cap8 converges the physical quartic spectrum.

### Glycine, internal torsion DVR and transverse bath

`prepare_glycine_dvr.py` reuses the existing
`trinity_esalci_glycine_d3bj/torsion_one_bath_constrained.py` benchmark and
`matrix_trinity.torsional_bath.solve_torsion_one_bath`. Its Galerkin matrices
include the full sampled 2D metric, mixed kinetic terms and volume element.
No parallel implementation of those operators is introduced.

Saved B3LYP-D3BJ/6-31G* scan, Hessians and dipole derivatives supply a periodic
torsion plus a constrained transverse mode (309.391 cm-1), with local ZPE from
the remaining 22 modes. A 32-point torsional grid, 16-point bath quadrature and
six bath functions define the reference. The full generalized overlap is
orthogonalized, then the torsional block is diagonalized. Hamiltonian and
property factorizations are checked against the original matrices.

| Torsional functions | Dimension | Selected | Max contraction gap error (cm-1) | Max PDVCI level error (cm-1) |
|---:|---:|---:|---:|---:|
| 16 | 96 | 91 | 7.1632 | 0.0000395 |
| 24 | 144 | 133 | 5.3427 | 0.0000430 |
| 32 | 192 | 180 | 5.3e-12 | 0.0001539 |

The full32 case is retained for eight roots: first gap 88.020475 cm-1,
maximum squared-moment error 3.13e-8 au, selected time 0.35 s. This is the
specified reduced torsion--bath model, not the final full-dimensional glycine
spectrum. `glycine_contracted/` saves all retained one-dimensional matrices.

### Hydrogen peroxide, periodic torsion and perturbative O--O stretching

`molecular/h2o2_oo_vpt2.py` uses the G16.C02 B3LYP/6-31G(d) periodic
torsion scan and the fixed ESALC-I quartic field. The torsion is DVR;
the O--O stretching ground-state energy is evaluated by diagonal VPT2 from
the cubic and quartic force constants and the local G, G', and G'' kinetic
coefficients. No O--O excited function enters the variational basis. The
64-, 128-, and 256-point grids give a first gap of 25.67446 cm-1 within
`5e-6` cm-1. The constant-metric limit reproduces the exact Morse
ground-state energy. `tests/test_pdvci_h2o2_oo_vpt2.py` checks both limits.
The earlier scripts with a variational O--O bath remain historical finite-
Hamiltonian solver controls and are not the physical stretching protocol.

### Hydrogen peroxide, fixed six-coordinate internal field

`molecular/h2o2_fixed_internal_quartic.py` reconstructs the complete G16.C02
ESALC-I quartic field at one reference geometry from the saved full tensors
and the matching normal-mode phase gauge. It changes the torsional variable
locally to `z = cos(phi) - cos(phi0)` and fits only pure torsional powers
`z^5` and higher to the saved full-cycle scan. No bath force constant or
torsion--bath coupling is made a fitted function of phi. The correction has
zero derivatives through fourth order at the reference by construction.
The periodic phi grid keeps both sheets of the cosine coordinate and both
tunnelling parities. The six-term correction differs from the 24 saved scan
energies by at most 11.13 cm-1. Six adjustable coefficients cannot generally
interpolate the thirteen distinct cosine nodes of the scan. This polynomial
control is not an exact interpolation of the surface.

`molecular/h2o2_fixed_internal_6d.py` uses all six internal coordinates in
one finite variational basis. Five ordinary-amplitude coordinates use one
fixed harmonic transformation at the reference. The torsion is periodic.
Its default DVR diagonal contains the saved electronic energy at every
24-point scan angle exactly. On a refined grid a periodic Fourier interpolant
passes through those same values. At nonzero bath displacement, the fixed
quartic mixed terms are added after subtracting the pure quartic torsion on
the grid. The earlier high-order polynomial fit remains available as
`torsion_surface="polynomial"` for comparison; its 11.13 cm-1 scan residual
does not apply to the default DVR surface. The model uses electronic energies
along the torsion and one quartic field at the minimum; it does not require
new transverse derivatives at every torsional point.
The kinetic metric is generated from the same fixed internal geometry chart;
its bath dependence is kept through G'' and its torsional dependence follows
from the geometry, without a moving transverse reference. The two equivalent
wells and their kinetic operator are symmetry projected before assembly.

| Bath total quantum cap | Torsion points | First splitting (cm-1) |
|---:|---:|---:|
| 3 | 24 | 21.63076 |
| 3 | 48 | 21.63076 |
| 4 | 24 | 21.63593 |
| 4 | 48 | 21.63593 |
| 5 | 24 | 21.65170 |
| 6 | 24 | 21.65104 |

The torsion-only model gives 25.45026 cm-1 with the same scanned potential.
The first six-coordinate pair has opposite parities to machine precision;
the 24-point Hamiltonian commutes with reflection within `1.4e-7` cm-1,
the electronic scan's numerical asymmetry. The former polynomial control
gives 21.15159 cm-1 at cap3, exposing the effect of its fit residual.

`molecular/h2o2_pdvci_6d.py` applies second-order dressed PDVCI selection
to exactly this six-coordinate Hamiltonian. It groups the periodic torsion
and the five-coordinate harmonic bath while preserving the saved reflection
parities. The reference is full diagonalization of the same finite matrix.
The first four levels give:

| Bath cap | Candidates | Selected | Iterations | Maximum level error (cm-1) | Splitting error (cm-1) |
|---:|---:|---:|---:|---:|---:|
| 2 | 504 | 126 | 11 | 0.000216 | 0.00000125 |
| 3 | 1344 | 244 | 21 | 0.000335 | 0.0000238 |

The selected roots retain parities `+,-,+,-`. The selection here concerns
energies; six-coordinate transition properties are not acquired in this
benchmark. Both selected and full calculations use the same directly sampled
torsional DVR diagonal.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/pdvci/molecular/h2o2_fixed_internal_quartic.py
OPENBLAS_NUM_THREADS=1 python benchmarks/pdvci/molecular/h2o2_fixed_internal_6d.py
OPENBLAS_NUM_THREADS=1 python benchmarks/pdvci/molecular/h2o2_pdvci_6d.py
OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_pdvci_h2o2_fixed_internal_quartic.py -q
```

### Independent Molpro control

`prepare_molpro.py` exports the archived H2CO quartic potential and cubic
dipole through XSURF. `molpro_surface_template.pot` supplies ASCII layout only;
its probe HF/STO-3G numerical data are replaced in `h2co_shared.pot`. The
preliminary HF/STO-3G command initializes Molpro dimensions; its Hessian,
frequencies and electronic energy do not supply the compared vibrational field.

Run `molpro_h2co_shared.inp` with Molpro 2025.3 in a directory containing
`h2co_shared.pot`. The control uses VAM=0 in POLY/VSCF/VCI, harmonic functions
without VSCF optimization, and a total occupation cap8. `reference=0` is
explicit: state-based excitation limits do not give the same finite space.
Native and external A1/B2/B1/A2 blocks contain 1001/896/588/518 functions.
The separate `molpro_h2co_selected.inp` exercises configuration-selective VCI.
It differs from conventional Molpro VCI by at most 0.0363 cm-1 and 0.123%
in intensity, using 545--863 functions per excited-state calculation (595
for the ground state). These independently selected spaces are distinct
from the common twelve-root benchmark above.

`report_molpro.py` reads high-precision XML variables, not the rounded printed
table. Full VCI agrees with Molpro within 1.89e-5 cm-1 and 0.0558 km/mol
(0.0529%). PDVCI uses 1238 states and differs by at most 0.0101 cm-1 and 0.0502%
in intensity. The small full-VCI property residual is reported explicitly.
This diagonal-kinetic control is separate from the full Eckart test above.
Cross-machine timings are not used to rank the programs.

## Common finite models: full VCI, PDVCI and vDMRG

`comparison_results.json` records identical 64-state matrices and properties.
`inputs/` stores modal integrals, operator terms and state order. These model
properties are in arbitrary units, with no populations or IR prefactors.

`scaling_accelerated_3_5.json` is the current requested-root selection run.
For the 1024-state rectilinear and DVR/metric models, PDVCI selects 37 and
40 configurations at errors below 0.001 cm-1 and 1e-5 in squared moments.
Complete selected times are 0.130 and 0.164 s, versus 0.707 and 0.733 s for
full VCI and 1.002 and 1.063 s for the benchmark MPS-DMRG at bond dimension4.
Times are medians of three warmed calls; allocation tracking is separate.
MPS timings include dense excited-state penalty projectors. These results do
not establish an asymptotic ranking or a general molecular advantage.

The solver enumerates the supplied finite candidate list and stores its sparse
connection graph. Selected matrices and perturbative amplitudes remain dense.
It does not build the full dense product matrix. Native scoring is parallelized
over external candidates: `workers=1` forces serial, `workers=0` automatically
uses up to four threads, and a positive number requests that count subject to
the runtime limit. The previous thread setting is restored. Fast-math is off.
Tests compare serial/parallel scores with independent complete reconstruction.

The scalar-reference and earlier timing reports retain the original
configuration-diagonal H0 solely as archived kernel measurements. They are not
timings of the current requested-root policy.

## Large-amplitude comparators

- MULTIMODE reaction-path: one torsion coupled to transverse normal modes;
  methanol (Bowman et al., 2007, DOI 10.1021/jp070398m).
- Torsional contraction: Carter, Handy and Bowman, 2009,
  DOI 10.1080/00268970802467986. Two contraction schemes concern one torsion.
- Torsional rovibrational intensities: Carter, Sharma and Bowman, 2011,
  DOI 10.1063/1.3604935, H2O2 against HITRAN.
- Two large-amplitude coordinates: Tew, Handy and Carter, 2006,
  DOI 10.1063/1.2338891, malonaldehyde reaction-surface Hamiltonian.
- GENIUSH/GENIUSH-Smolyak and pruned multidimensional DVR: match kinetic
  operator, volume element and surface before comparing selection accuracy.

A joint two-coordinate DVR contraction is a useful next extension when the
LAM coordinates are strongly coupled. The current molecular validation has
one torsion and one bath coordinate. Numerical MULTIMODE/GENIUSH comparisons
remain distinct from the completed Molpro comparison.

`pdvci_model.tex` is the versioned snapshot of the separate PDVCI manuscript
maintained in `Documents/git/manuscripts/PDVCI`; it is not part of the completed
TRINITY manuscript. All tables refer to the saved reports above.

## Shared target spaces and domain controls

The recommended `solve_grouped_selected_vci` driver defaults to one shared
selected space per saved symmetry. `GroupedSelectionSettings(grouping="energy",
energy_windows_cm=((0, 2000), (2000, 5000)))` splits targets into energy windows
and symmetry sectors. `grouping="state"` retains the single-target option.
Strongly mixed same-symmetry groups merge automatically; `merge_amplitude`
and the solver denominator tolerance control this behavior. Sparse operator
matrices and archived modal integrals are constructed once and shared.

`product_states` accepts `maximum_quanta_per_mode` (one integer or a tuple),
`maximum_total_quanta`, and `energy_interval_cm=(low, high)`. Candidate bounds
are inclusive and use sums of saved modal energies above the modal ground
levels. For DVR, a quantum number means the ordinal saved level. Requested
limits exceeding stored modal dimensions are rejected. Enumeration prunes
partial products before constructing the full Cartesian product.

Target windows are separate from candidate limits. They use initial
variational root energies relative to `energy_origin_cm` (default: the lowest
initial root), with half-open intervals. `target_energy_interval_cm` selects
all initial roots in an interval; alternatively `target_root_indices` names
initial roots explicitly. The initial P space must contain the targets.
Root identity is tracked by overlap. Perturbative intermediates can lie
outside the target window, within the candidate domain.

`grouped_transition_matrix` dresses **both** endpoint spaces through second
order, including hot transitions and cross-symmetry moments. Cross-group
intensity-removal scores are cached and validated against explicit removal
of each intermediate. Selection never assumes that a zero dipole inside a
symmetry block means zero transitions out of that block.

`molecular/h2co_grouped_spaces.py` compares symmetry, energy-window, and
single-state selection against the same 3003-state full H2CO Hamiltonian.
The outputs are recorded in `molecular/h2co_grouped_spaces.json`.

For a default request for the lowest N roots, `neighbor_guard_cm` (default
25 cm-1) automatically includes initial roots above the Nth within that gap.
The solver follows all these roots and reports the lowest N final roots.
This guards against root reordering at the target boundary; explicit root
indices and explicit target intervals preserve their named target identities.
The guard was verified on an exact crossing fixture and is exercised by the
H2CO benchmark, which requests twelve roots and guards one neighbor.

The starting target in adaptive selection is already dressed through second
order. This is the VPT2-like reference built on harmonic SAM functions plus
contracted DVR LAM functions. It does not replace the perturbative H0, which
remains the full selected block plus the diagonal external block. First- and
second-order multi-mode wave-function corrections are retained in the
canonical wave operator. VSCF can be useful upstream for contracting LAM DVR
functions in a mean field of the SAM bath; the modal archive accepts those
integrals. The reported glycine test uses the saved reduced-dimensional DVR
Hamiltonian and retains LAM--SAM coupling in the many-mode operator. It does
not perform a separate self-consistent LAM--SAM VSCF cycle. For SAM, harmonic
modals plus the perturbative dressing define the reference used here.

For coupled LAM/SAM levels, `state_averaged_mcscf` provides an optional
multiconfigurational modal contraction before selected VCI. It minimizes a
weighted average of requested CI roots in a common product space. Root indices
or an energy interval and weights are configurable. The optimizer uses all
saved Hamiltonian factors, including the curvilinear kinetic terms, and can
reuse saved one-dimensional symmetry characters to restrict modal rotations.
It transforms all one-mode integrals and properties into the new basis. Its
output can be passed directly to the existing selected solver, which then
rebuilds the perturbative dressing in that basis. The routine constructs the
full CI matrix and the requested exact roots of the chosen LAM/SAM block to
form state-averaged natural modals. A BFGS optimization in nonredundant modal
rotations follows, with a nonlinear residual solve near stationarity. The
strict modal-gradient threshold is checked on the final physical modals.
This is intended for a small strongly coupled subsystem rather than the full
molecular mode space. By default, failure to reach the requested gradient
threshold raises an error, so an unconverged modal basis cannot silently enter
the selected calculation.

The H2CO grouped calculation reports twelve lowest dressed roots from a
thirteen-root guarded solve. The measured results are:

| Group | Independent spaces | Sum of selected sizes | Maximum band error (cm-1) | Maximum significant IR error | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symmetry | 4 | 1312 | 0.00904 | 0.0574% | 17.34 |
| Symmetry and energy window | 7 | 1815 | 0.01143 | 0.0904% | 23.79 |
| Single state | 12 after one merger | 5791 | 0.00041 | 0.0020% | 57.94 |

The state-specific run uses a stricter property threshold of 1e-9 versus
3e-8 atomic units for the shared runs. All three satisfy the specified
accuracy criteria. The saved glycine one-torsion/one-bath Hamiltonian can be
tested without new electronic-structure points with
`python benchmarks/pdvci/molecular/glycine_mcscf.py`. The script compares
direct modal truncation, state-averaged contraction, full VCI, and selected
VCI after contraction, including dipole intensities. MC-SCF remains optional:
reduction in the selected space must be judged at the same energy and
intensity tolerances, and the optimizer reports convergence rather than
assuming it.

With eight equally weighted glycine roots and a 1e-6 cm-1 gradient threshold
on one CPU thread, the 28 x 6 block converges in about 0.4 s and reproduces
the full-block first eight gaps and significant IR bands within numerical
precision. The 24 x 6 block converges in about 2 s with a maximum gap error
near 1e-8 cm-1. A much harder 16 x 4 truncation also reaches the gradient
threshold, but takes about 10 s and leaves a 1.67 cm-1 gap error. In this
glycine example, selected VCI retains most of each contracted product space;
the MC-SCF stage does not reduce total solver cost. It therefore remains
optional and is not enabled for ordinary PDVCI calculations.
