std2 backend for LINK and KEYMAKER
=================================

The protocol ``link-std2-spectrum.v1`` delegates vertical spectra to the external
std2 executable. The resident FAST_TDA implementation remains XTB-sTDA.
The adapter is ``matrix_link.std2`` and is exported through ``matrix_link``.

Input contract
--------------

Supply a converged ground-state Molden file at the geometry of interest. The
producing backend owns the reference calculation, its energy and its gradient.
Declare the std2 Molden style: 0 ORCA/xTB, 1 Turbomole, 2 Molpro, or 3
TeraChem/Gaussian. A style number alone does not certify another producer's AO
ordering or normalization. In particular, PySCF spherical/Cartesian d-shell
exports require their own interoperability qualification. The adapter only
normalizes ``[Atoms] (AU)`` to ``[Atoms] AU``; it does not alter the coordinates
or repair orbitals. No bad-wavefunction override is enabled.

Choose ``stda``, ``stddft``, ``xstda`` or ``xstddft``. Global models require an
explicit exchange fraction matching the reference. XsTD models also accept
native ``CAMB3LYP``, ``wB97XD2``, ``wB97XD3`` and ``wB97MV`` presets, which are
mutually exclusive with a global exchange fraction. Functional parameters and
the reference wavefunction must describe the intended calculation.

Execution
---------

Prepare the input and display the resource plan::

    matrix-keymaker --backend std2 --std2-spectrum \
      --std2-molden /absolute/path/reference.molden \
      --std2-workdir /absolute/path/new-run \
      --std2-style 3 --std2-method stda --std2-exchange 0.25 \
      --std2-window-ev 7 --std2-threads 4 --backend-memory-gb 4

Repeat the same command with ``--authorize-launch-plan-sha256 DIGEST`` using
the displayed digest, following the existing KEYMAKER execution contract.
Use ``--executable`` or ``MATRIX_STD2_EXE`` to select a binary. The default
lookup also supports Homebrew and ``~/.local/bin/std2``.

For a matching CAM-B3LYP reference replace the model/exchange options with::

    --std2-method xstddft --std2-rsh-preset CAMB3LYP

Each execution requires a separate work directory. Before execution the
directory may contain only the prepared ``reference.molden`` and
``std2-request.json`` files. Remote staging is not part of this version: run
the protocol on the target machine with its input available there.

Output and scope
----------------

``spectrum.json`` contains one-based root indices, excitation energies in eV,
length/velocity oscillator strengths, rotatory strengths in 10^-40 cgs units,
input hashes, executable version/hash and protocol/library fingerprints.
The original output is retained as ``reference.out`` and ``tda.dat``.
The adapter requires both normal completion and valid spectral rows: a zero
process return code is insufficient because Fortran STOP may return zero.

Root identity and APOC
----------------------

Every run requests all computed eigenvectors with ``-vectm 0`` and records
the native eigenvector file and its SHA-256. The adapter
``matrix_apoc.electronic_state_from_std2`` converts restricted ``ciss_a`` (TDA)
or ``sing_a`` (RPA), and unrestricted ``ucis_a`` / ``unrs_a`` eigenpairs into APOC ``ExcitedState``
transition densities in the AO basis. RPA files contain both X+Y and X-Y;
both are retained when reconstructing the transition density. The full input
MO ordering, including zero amplitudes outside the selected space, is used.
Unrestricted alpha and beta transition densities remain separate for overlap
matching, so their cancellation in the spin sum does not erase state identity.
This is the spin-conserving UHF/UKS path. Restricted open-shell Molden exports
with fractional occupations and spin-flip manifolds are not implicitly converted.

Use the existing APOC ``cross_ao_overlap_from_molden`` and
``follow_excited_state`` APIs with the reference and candidate AO metrics.
APOC owns overlap, phase, ambiguity, root identity and strict rejection.
Its existing defaults are minimum overlap 0.70 and ambiguity margin 0.05.
LINK does not implement another matching algorithm or assume the same energy
index identifies the same physical state across geometries.

The importer can consume a backend-produced APOC ``ground_state`` with the
exact same MO order and phases as the Molden input. Otherwise it uses the
existing APOC Molden importer, which depends on PySCF and has its producer
limitations (for example, combined ``sp`` shells are not accepted by that
loader). MO orthonormality is checked in the APOC AO metric. Ground-state
energy and gradient ownership remains with the original backend.

The spectral file prints energies to 0.0001 eV. Geometry workflows consume the
native eigenpair energies instead of the rounded spectral file. Upstream std2
stores these eigenvalues in ``real*4``: printing more digits does not make them
double precision. Derivative step convergence therefore needs numerical
qualification for the chosen system and model.

Optimization and Hessians
-------------------------

``link-std2-optimization.v1`` uses the existing LINK optimizer in SONIC or
SYCART coordinates; ``link-std2-hessian.v1`` uses its existing central
Cartesian gradient-difference Hessian routine. The composition is::

    E(state) = E(S0, reference backend) + excitation(std2, APOC-selected root)
    g(state) = g(S0, reference backend) + central FD of excitation(std2)
    H(state) = central FD of the complete g(state)

The public std2 2.0 sources installed here do not expose a nuclear excitation
gradient. The analytical gradients mentioned on p. 152501-2 of Beaujean et al.,
J. Chem. Phys. 165, 152501 (2026), DOI 10.1063/5.0349975, concern TD-DFT+TB.
The adapter computes only the missing excitation derivative. It requests the
analytic S0 gradient from the reference backend at the central point and only
S0 orbitals/energy at the excitation-gradient displaced points.

Each point reconverges the reference and exports its same-point orbitals.
APOC follows central candidates from the last accepted geometry; all internal
gradient branches follow their frozen central state. Hessian branches all use
the same accepted Hessian center and never advance that reference. Failed
overlap or ambiguous assignments propagate as LINK state-resolution failures.
No alternative root matching algorithm or new ground-state gradient is added.

Example reference configuration ``reference.json``::

    {
      "backend": "pyscf",
      "method": "PBE0",
      "reference": "UKS",
      "basis": "sto-3g",
      "density_fitting": false,
      "conv_tol": 1e-11,
      "conv_tol_grad": 1e-8
    }

Example preparation for an open-shell state (the input must contain its
ORACLE/SMITH coordinate definition)::

    matrix-keymaker --backend std2 --std2-optimize \
      --structure /absolute/path/molecule.xyzin \
      --std2-reference-config /absolute/path/reference.json \
      --std2-workdir /absolute/path/new-optimization \
      --std2-style 3 --std2-method stda --std2-exchange 0.25 \
      --std2-window-ev 20 --electronic-state 1 --multiplicity 2 \
      --std2-gradient-step-bohr 0.01 --std2-hessian-step-bohr 0.01 \
      --std2-threads 4 --backend-memory-gb 4

For a standalone Hessian replace ``--std2-optimize`` with ``--std2-hessian``
and use a new run directory. Both workflows use the same exact launch-plan
authorization as spectra. Optimization requests a final Hessian as well.
Results are written to ``std2-geometry-result.json`` with the Keymaker
protocol fingerprints. Continuation of existing geometry runs is not enabled.

Other reference backends connect through a command provider::

    {"backend": "command", "command": [
      "/absolute/path/reference-wrapper", "{request}", "{result}"
    ]}

The wrapper reads ``matrix.link.std2.ground_request.v1`` (atoms, coordinates
in angstrom, charge, multiplicity and require_gradient) and writes::

    {
      "schema": "matrix.link.std2.ground_point.v1",
      "converged": true,
      "energy_hartree": -75.0,
      "gradient_hartree_per_bohr": [0.0, 0.0, 0.0],
      "molden": "ground.molden",
      "coordinates_angstrom": [[0.0, 0.0, 0.0]]
    }

The illustrative vector lengths above must be replaced by the actual 3N
gradient and N-by-3 geometry. The gradient may be null only when not requested.
The wrapper must preserve atom order/frame and export the same converged
wavefunction. Molden producer conventions remain explicit. The initial
native PySCF connection reuses ``PySCFResidentCalculator`` and its gradient
scanner; external wrappers can use any backend satisfying this contract.

Installation inventory, 2026-10-21
-----------------------------------

* This Mac: existing ``/opt/homebrew/bin/std2``, banner version 2.0.
* Mac Studio: existing ``/opt/homebrew/bin/std2``, banner version 2.0;
  added ``~/bin/std2`` symlink because Homebrew bin was absent from SSH PATH.
* Oracle: compiled upstream commit
  ``8d50f9f2a4b66b534e19bb8a99524be6b7153a47`` under
  ``~/apps/std2-8d50f9f`` using GNU Fortran 8.5, OpenBLAS and the Meson
  libcint 6.1.3 subproject. ``~/.local/bin/std2`` points to the retained build;
  the build tree contains its runtime libcint and must be retained.
  PATH and MATRIX_STD2_EXE were added to ``~/.bashrc``. The runtime banner
  reports 2.0; the upstream Meson project metadata still reports 1.6.1.

The same upstream water/STO-3G Molden input completed on all three hosts.
The four sTDA energies were 14.0839, 16.8121, 17.5071 and 19.8865 eV on each.
Oscillator strengths agreed within 0.000001; tiny near-zero rotatory strengths
varied with the platform. These are installation diagnostics, not a scientific
qualification of all producers, basis sets or functionals. Local diagnostics
also exercised the four method routes and the native CAM-B3LYP option.
The restricted TDA/RPA state adapters were exercised with a compatible
Molden producer; APOC recovered the reference state from reordered candidates
with normalized self-overlap equal to one within floating-point precision.
This does not qualify continuity across displaced geometries.

Upstream source and build instructions:
https://github.com/Theoretical-Chemistry-Group-UCLouvain/std2

Numerical qualification, 2026-10-21
-----------------------------------

The reproducible driver is ``tools/qualification/qualify_std2_geometry.py``::

    python tools/qualification/qualify_std2_geometry.py \
      --workdir /absolute/path/new-validation \
      --output /absolute/path/report.json

``--quick`` exercises closed/open-shell point gradients and state tracking
without optimization or Hessian acquisition. The full run covers sTDA,
sTD-DFT, XsTDA, XsTD-DFT and a matching CAM-B3LYP/XsTDA reference, using
water and the NH2 radical in STO-3G. Independent total-energy differences
at 0.01 bohr are compared to hybrid gradients whose excitation term uses
0.02 bohr. The maximum observed gradient error was 1.34e-4 hartree/bohr;
all seven cases passed the declared 3e-4 threshold. Phase changes and
spin-resolved state identity are checked independently.

The default 0.01 bohr geometry workflow converged LiH in six steps and NH2
in five, with respectively one and three real vibrational frequencies.
For LiH, Hessians acquired with 0.01 and 0.02 bohr gradient-difference
steps differed by at most 2.09e-3 hartree/bohr^2. The bond curvature from
the latter differed from an independent 0.04 bohr energy-curvature
calculation by 2.05e-4 hartree/bohr^2. These figures describe the tested
models and steps; they do not certify other basis/producer conventions,
degenerate roots, or arbitrary derivative accuracy from real4 eigenvalues.

The complete local results are stored in
``docs/reports/std2_geometry_validation_local_20261021.json``.
The targeted std2/APOC/Keymaker regression suite contains 41 passing tests.

Installed runtime checks on Mac Studio and Oracle also passed: 41 regression
tests on each host and the quick closed/open-shell numerical qualification.
The corresponding reports are
``docs/reports/std2_geometry_validation_macstudio_20261021.json`` and
``docs/reports/std2_geometry_validation_oracle_20261021.json``.
The editable matrix-core, matrix-apoc and matrix-gui installations on those
hosts were aligned to the synchronized checkout, replacing stale release
paths in the installed environments. The terminal entry point is
``matrix-keymaker``.
