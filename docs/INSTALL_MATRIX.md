# MATRIX Installation Notes

MATRIX is the framework name for the integrated repository.  Compatibility
package and command aliases remain available, but the installation contract
covers the whole MATRIX workflow and the individual scientific-tool GUIs.

These notes describe a macOS-first scientific workstation setup. Linux systems
use the same Python environment and package layout, but install external
viewers through the local distribution package manager.

## Required Base Tools

Install the command-line and build utilities first:

```bash
xcode-select --install
brew install git python gcc make cmake pkg-config
```

`gcc` provides `gfortran`, which is required for strict Fortran77 backends and
for building Molden from source when no binary package is available.

## MATRIX / ORACLE Environment

From a fresh checkout:

```bash
export MATRIX_HOME=/path/to/your/MATRIX
export MATRIX_VENV=/path/to/your/matrix-venv
cd "$MATRIX_HOME"
source scripts/matrix_env.sh
matrix-build
matrix-run-check
```

`matrix-build` is the first-install command. It installs the editable MATRIX
packages and compiles the architecture-local C++17 extensions
`matrix_chem._chem_native`, `matrix_mifune._mifune_native` and
`matrix_zaff._zaff_native`. Use `matrix-set` in subsequent shells to load the
recorded environment without reinstalling packages. The installer chooses both
paths; no directory from the developer's machine is assumed by MATRIX.

`matrix-set` activates the configured MATRIX environment and adds package `src`
directories to `PYTHONPATH`; it does not install or update packages. The core
runtime dependencies installed by the package metadata include:

- `numpy`
- `scipy`
- `matplotlib`
- `pandas`
- `sympy`
- `pytest`
- `rdkit`

SMILES parsing and Cartesian seeding use the internal SWITCH package. RDKit is
not used by that path; the convenience environment still includes it for
legacy MMFF/UFF realization, 2D depiction and conformance tests. Pandas and
SymPy are part of the runtime stack because the vendored
WMS-Rot Hamiltonian engine uses them for line-list tables and Wigner algebra.
GUI dependencies are optional and can be installed explicitly:

```bash
matrix-install-gui-deps
```

This installs the declared GUI stack, including `PySide6`.

## Development Tools

`ruff` is the preferred local linter/formatter gate for Python code. Install it
inside the active ORACLE environment:

```bash
cd "$MATRIX_HOME"
source scripts/matrix_env.sh
matrix-set
python -m pip install ruff
```

Then run:

```bash
python -m ruff check .
python -m ruff format --check .
```

## Shared Diagonalizer And GPU Acceleration

GF, DVR, VCI/Davidson, vibro-rotational normal-mode extraction and the local
WMS-Rot rotational engine use the shared MATRIX diagonalizer in
`matrix_numerics.diagonalizer`. By default it chooses GPU acceleration only when a
supported GPU backend is already available and the matrix is large enough to
justify transfer overhead. Otherwise it uses SciPy/NumPy LAPACK on CPU.

The main controls are:

```bash
export MATRIX_DIAGONALIZER_BACKEND=auto
export MATRIX_DIAGONALIZER_GPU_MIN_SIZE=128
export MATRIX_DIAGONALIZER_STRICT_GPU=0
```

Use `MATRIX_DIAGONALIZER_BACKEND=gpu` only when a GPU package is installed.
Install CuPy or PyTorch manually in the active ORACLE environment because the
right package depends on the workstation:

- NVIDIA/CUDA: install the CuPy or PyTorch build matching the CUDA driver.
- Apple Silicon: install PyTorch with MPS support.
- CPU workstations: no extra package is needed.

## Visualization Programs

MATRIX delegates visualization to external programs. The GUI must not
parse or render private chemistry data when a shared section or external viewer
already owns that task.

| Program | Role | Required by |
| --- | --- | --- |
| Avogadro 2 | 3D structure editing, visual inspection and coordinate cleanup | Structure tab, molecular editing |
| Molden | X11 molecular/orbital/vibration viewer for Molden, Gaussian and related files | Electronic viewer, legacy-style orbital/vibrational inspection |
| MOrbVis browser | Browser-based WebGPU/CPU viewer for Molden and Cube files | Electronic viewer fallback or publication-quality orbital images |
| WMS-Rot local engine | Vendored first-party rotational Hamiltonian and line-list engine | Rotational spectroscopy simulation |
| WMS-Rot browser | Browser/Pyodide rotational spectrum reference workflow | Rotational spectroscopy comparison and WMS-Rot input bridge |
| XQuartz | X11 display server needed by Molden on macOS | Molden GUI |
| WebGPU-capable browser | MOrbVis acceleration; CPU fallback is available when WebGPU is absent | MOrbVis |

### Avogadro 2

Install Avogadro from Homebrew:

```bash
brew install --cask avogadro
```

Homebrew installs `Avogadro2.app`. If the `avogadro2` command is not placed in
`PATH`, either set the GUI executable field to:

```text
/Applications/Avogadro2.app/Contents/MacOS/Avogadro2
```

or create a local command shim:

```bash
ln -sf /Applications/Avogadro2.app/Contents/MacOS/Avogadro2 /opt/homebrew/bin/avogadro2
```

### MOrbVis Browser Fallback

If Molden is not installed, or if XQuartz is not available, use MOrbVis in a
browser for orbital and density visualization from Molden or Cube files.

The ORACLE Electronic GUI exposes a `MOrbVis` button that opens:

```text
https://yasuaki-ito.github.io/morbvis/
```

Because browsers protect local files, ORACLE opens the application URL and the
user loads the `.molden`, `.molden.input`, `.cube` or `.cub` file from inside
the browser UI. MOrbVis uses WebGPU when available and falls back to CPU/Web
Workers when WebGPU is unavailable.

The `Open Selected` button in the Electronic tab chooses MOrbVis automatically
for selected Molden/Cube records when Molden or XQuartz is not available.

The reference paper is stored in:

```text
bibliography/morbvis-browser-based-molecular-orbital-visualization-with-webgpu-accelerated-on-the-fly-evaluation.pdf
```

### WMS-Rot Local Engine And Browser Reference

MATRIX includes a first-party WMS-Rot snapshot in:

```text
external/wmsrot-site/
```

The callable Python Hamiltonian engine is vendored as:

```text
packages/matrix-rovib/src/matrix_rovib/vendor/wmsrot_engine.py
```

It requires the same scientific Python stack as the browser Pyodide engine:

```bash
python -m pip install numpy pandas sympy matplotlib
```

Run the local engine from normalized `xyzin` data with:

```bash
matrix lock rotor-spectrum molecule.xyzin --out molecule.rotational.csv
```

The Rotational Spectroscopy workbench can also open the WMS-Rot browser
application:

```text
https://www.skies-village.it/webtools/wmsrot/
```

Generate a compatible input file from the MATRIX container with:

```bash
matrix lock rotor-input molecule.xyzin --out molecule.wmsrot.txt
```

WMS-Rot browser code is treated as a reference and compatibility target.
Production MATRIX rotational spectroscopy calls the vendored WMS-Rot Python
engine through `matrix-rovib` over shared `xyzin` sections.

### Molden On macOS

Molden is not currently available from the default Homebrew or conda channels
on this Apple Silicon workstation. Build it from the official source tarball:

```bash
brew install gcc libx11 libxmu
mkdir -p "$MATRIX_HOME/.external/molden-build"
cd "$MATRIX_HOME/.external/molden-build"
curl -L -o molden7.3.tar.gz https://ftp.science.ru.nl/Molden/molden7.3.tar.gz
tar -xzf molden7.3.tar.gz
cd molden7.3
make clean
rm -f src/atomdens.o
make molden \
  FFLAGS='-O3 -funroll-loops -DDARWIN -fallow-argument-mismatch' \
  CFLAGS='-g -std=gnu90 -Wno-return-type -Wno-error=implicit-function-declaration -Wno-implicit-function-declaration -DDARWIN -I/opt/homebrew/include -DDOBACK -DHASTIMER -DCOLOR_OFFSET=0.0 -Wno-logical-op-parentheses -Wno-tautological-pointer-compare -Wno-tautological-constant-out-of-range-compare' \
  LIBS='-L/opt/homebrew/lib -lX11 -lm' \
  LDR=gfortran
cp bin/molden /opt/homebrew/bin/molden
chmod 755 /opt/homebrew/bin/molden
molden -h
```

The `rm -f src/atomdens.o` step is intentional: the upstream tarball can carry
a precompiled Linux/x86-64 object that cannot be linked into a macOS arm64
binary.

Molden needs XQuartz to open windows on macOS.

## XQuartz On macOS

Install XQuartz from Terminal:

```bash
brew install --cask xquartz
```

This runs the official macOS package installer and may ask for the administrator
password. A non-interactive shell cannot provide that password; run the command
yourself in Terminal.app, not from an automated Codex command.

Alternative manual installation:

1. Open `https://www.xquartz.org/releases/`.
2. Download the current stable `.dmg`.
3. Open the `.dmg`.
4. Double-click `XQuartz.pkg`.
5. Follow the installer prompts and enter the administrator password.
6. Log out and log back in, or reboot.
7. Start XQuartz once from `/Applications/Utilities/XQuartz.app`.

Verify after logging back in:

```bash
test -d /Applications/Utilities/XQuartz.app && echo "XQuartz app installed"
test -x /opt/X11/bin/Xquartz && echo "XQuartz server installed"
open -a XQuartz
molden -h
```

If `molden molecule.molden` reports that it cannot open the display, log out
and back in again so XQuartz startup files and `DISPLAY` handling are loaded.

## QM And External Calculation Utilities

These tools are optional but used by specific MATRIX workflow and ORACLE GUIs:

| Utility | Role | Notes |
| --- | --- | --- |
| GDV executable or `matrix-gdv` wrapper | Preferred QM jobs, Hessians, FCHK, rovibrational logs | `matrix-set` selects `matrix-gdv`; set `MATRIX_GDV_DIR` only for a non-standard installation |
| Gaussian 16 executable | External-user compatibility checks only | Select `g16` explicitly in the GUI or CLI `--executable g16` |
| `formchk` | Convert Gaussian checkpoint files to FCHK | Used by `matrix gaussian formchk` |
| Molpro | External QM job launcher and output source | Launched by `matrix molpro run`; parsed only by `matrix-molpro` adapters; Molden files produced by the job are registered with `matrix molpro molden` |
| ORCA | External QM job launcher and output source | Launched by `matrix orca run`; `matrix orca promote` writes final geometry and `#CARTESIAN_HESSIAN` when ORCA prints a Cartesian Hessian; `orca_2mkl` is used by `matrix orca molden` |
| MRCC | External QM launcher and output source | Set `MATRIX_MRCC_EXE` to the absolute `dmrcc` path, or make `dmrcc` available in `PATH`. The adapter adds the executable directory to child `PATH` automatically, so MRCC can find `minp`, `scf`, `ccsd`, and its other sibling programs on every platform. LINK maps `processors` to `OMP_NUM_THREADS`, `memory_gb` to `mem=`, and an optional `mpitasks=N` route keyword to the launch resource contract. The binary `GRAD` artifact is preferred for full-precision gradients, with printed gradients used as a portable fallback. |
| xTB | Semiempirical QM launcher, point-gradient and GF Hessian source | Launched by `matrix xtb run`; `matrix-xtb` parses total energies, final/companion XYZ geometries, native `gradient`, `hessian` and `vibspectrum` files. Hessian import also needs the xTB output for exact version/GFN provenance. Set `MATRIX_XTB_EXE` to override `xtb`. |
| GFN-FF Python binding | Transitional in-process force-field reference | Install `matrix-xtb[gfnff]` on a supported Python platform. LINK then uses the compiled libxtb API with one persistent topology and no child processes; if the binding is absent, the force-field resolver falls back explicitly to `xtb --gfnff`. This reference remains distinct from the fail-closed native ARCHITECT/ZAFF migration. |
| PySCF | Python-native QM launcher and structured point-gradient/Hessian source | Install `matrix-pyscf[dispersion]` for the canonical PBE0/def2-SVP+D3(BJ)-ATM path. MATRIX resolves the approved shared dispersion contract and uses the public `dftd3.pyscf` API for its energy and gradient; it does not patch PySCF or use the incompatible `pyscf-dispersion` wheel. Generate self-reporting point inputs with `matrix_pyscf.write_pyscf_point_input` or Hessian/frequency inputs with `write_pyscf_hessian_input`, launch with `matrix pyscf run`, and parse the structured result. Set `MATRIX_PYSCF_EXE` to override `pyscf-python`. |
| Psi4 | Open-source QM backend and Molden orbital source for APOC | Psi4 exposes energies, Cartesian gradients and Hessians through its Python API and writes complete Molden orbital files for the common APOC CM5/Mayer analysis. Set `MATRIX_PSI4_EXE` to override `psi4`. |
| eT | Specialist HF/coupled-cluster backend for LINK | MATRIX writes eT inputs, launches and monitors the job, and returns energies with analytical ground-state HF/CCSD and all-electron excited-state EOM-CCSD gradients. EOM-CCSD excited-state analytical gradients with frozen core are unsupported and are rejected by the input contract; use energy-only mode, in which LINK builds adaptive, parallel gradients along totally symmetric SONICs. A Cartesian `3N` mode is diagnostic only. Set `MATRIX_ET_EXE` to the absolute `eT_launch.py` path. |
| Browser | Opens MOrbVis and future HTML reports | Prefer Chrome/Edge/Safari versions with WebGPU support |

For example, configure an installation without changing the global shell
`PATH`:

```bash
# Linux example
export MATRIX_MRCC_EXE=/opt/MRCC/2023-08-28.binary/dmrcc

# macOS example; use the actual mounted installation path
export MATRIX_MRCC_EXE=/Volumes/MRCC/mrcc-macos/dmrcc
```

For a remote xTB Hessian job, fetch and promote the complete checksummed bundle
atomically into an existing SONIC `xyzin`:

```bash
matrix qm remote-fetch JOB --machine ORACLE \
  --promote xtb-hessian --xyzin molecule.xyzin
```

The fetch manifest records SHA-256 digests for the native output, `hessian`,
input XYZ geometry, `vibspectrum` and remote metadata. The promoted
`#CARTESIAN_HESSIAN` records the xTB version, GFN Hamiltonian, and SHA-256 of
the three scientific artifacts. Import rejects a frequency count different
from 3N-6 for nonlinear molecules or 3N-5 for linear molecules.

Local GF imports use the same validation and provenance path:

```bash
matrix gf --hessian-engine xtb --hessian-file run/hessian \
  --hessian-xtb-geometry run/xtbopt.xyz \
  --hessian-xtb-spectrum run/vibspectrum \
  --hessian-xtb-output run/xtb.out --xyzin molecule.xyzin \
  --write-hessian-section

matrix gf --hessian-engine pyscf --hessian-file run/pyscf.out \
  --hessian-pyscf-input run/hessian_job.py --xyzin molecule.xyzin \
  --write-hessian-section
```

Remote PySCF Hessian results can likewise be promoted with
`--promote pyscf-hessian` when the self-reporting Hessian input was used.

All Hessian sources now pass through `matrix_qm.HessianInput` and
`matrix_qm.hessian_input_from_engine`.  This is the only Cartesian-Hessian
contract consumed by TRINITY GF and by LINK/TRINITY Hessian seeds: coordinates
are bohr, force constants are hartree/bohr squared, masses are amu, native
provenance is preserved, and dimensions, finiteness and symmetry are checked
once at the common boundary.  The xTB native bundle and the structured PySCF
result therefore use their strict native readers without a lossy intermediate
text conversion.

All QM output parsing must go through the single adapter for that external
format. Scientific tools consume normalized `xyzin` sections and must not parse
Gaussian, Molpro, ORCA or MRCC output privately.

For the private `oracle` Linux host, MATRIX provides SSH/SCP wrappers around
the remote `~/matrix/bin/matrix-submit` helper:

```bash
matrix qm remote-submit job.gjf --engine gdv32 --machine ORACLE \
  --processes-per-job 1 --threads-per-process 8 --memory-per-job-gb 32
# Review the printed plan; the first invocation launches nothing.
matrix qm remote-submit job.gjf --engine gdv32 --machine ORACLE \
  --processes-per-job 1 --threads-per-process 8 --memory-per-job-gb 32 \
  --authorize-launch-plan-sha256 EXACT_SHA256_PRINTED_ABOVE
matrix qm remote-status --machine ORACLE
matrix qm remote-fetch JOB_NAME --machine ORACLE --dest runs
matrix qm remote-fetch JOB_NAME --machine ORACLE --dest runs --promote orca --xyzin molecule.xyzin
```

Human-triggered QM calculations should normally pass through Keymaker.  Both
Keymaker and the direct CLI require a calculation-specific authorization bound
to the exact input hash, backend command, host, process/thread counts,
concurrency and maximum memory.  Changing any of them invalidates the approval.

`remote-fetch` copies the `native_output` recorded in the remote `metadata.txt`
and writes a local `remote_qm_fetch_manifest.json`.  Promotion into `xyzin`
remains adapter-based: `molpro`, `orca`, `xtb-hessian`, `pyscf-hessian` and the explicit Gaussian modes
(`gaussian-log-hessian`, `gaussian-rovib`, `gaussian-electronic`,
`gaussian-fchk`) are the supported promotion choices.

## Post-install Checks

Run:

```bash
source "$MATRIX_HOME/scripts/matrix_env.sh"
matrix-set
matrix-run-check
PYTHONPATH=. pytest -q
```

For viewer checks:

```bash
command -v avogadro2 || echo "Use /Applications/Avogadro2.app/Contents/MacOS/Avogadro2 in the GUI"
command -v molden || echo "Molden missing; use MOrbVis browser for Molden/Cube orbital files"
command -v orca_2mkl || echo "orca_2mkl missing; ORCA GBW to Molden conversion is unavailable"
open -a XQuartz
python -m webbrowser -t https://yasuaki-ito.github.io/morbvis/
```
