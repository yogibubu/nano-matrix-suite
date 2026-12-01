# MATRIX Environment Helpers

MATRIX keeps sourceable shell helpers in the repository instead of editing a
personal shell startup file implicitly. Source the helper once per shell:

```bash
export MATRIX_HOME=/path/to/MATRIX
source "$MATRIX_HOME/scripts/matrix_env.sh"
matrix-build
```

The helper defines:

- `matrix-build`: perform the first source installation and start Keymaker in system mode.
  The interview records MATRIX/project directories, QM engines, viewers and
  local/remote machine limits in `MATRIX_CONFIG_DIR/environment.json`; it
  writes and loads `environment.sh`, then stops without creating a project.
- `matrix-set`: load the previously recorded environment in the current shell
  without repeating installation or the system interview.
- `matrix-runtime-set`: internal non-interactive helper that loads the recorded
  environment for launch, test and maintenance commands without repeating the
  system interview.
- `matrix-unset`: deactivate the MATRIX virtualenv/conda env when active,
  restore the previous `PATH`, `PYTHONPATH` and working directory saved by
  `matrix-set`.
- `matrix-gui`: load the recorded system profile and open Keymaker in graphical project
  mode. The avatar elicits the objective, creates the named project and guides
  the auditable workflow. It always enters through Keymaker.
- `matrix-cli`: open the terminal Keymaker. It asks whether to create a guided
  project or use a CLI and requires confirmation before executing an explicit
  `matrix` action.
- `matrix-run`: compatibility alias for `matrix-gui`.
- `matrix-run-bg`: launch the same target in background with a log file.
- `matrix-run-check`: verify the current Python can import the core scientific
  runtime stack and report optional external viewers such as Molden.
- `matrix-install-runtime-deps`: explicitly install/upgrade the core runtime
  stack in the active MATRIX environment.
- `matrix-test`, `matrix-test-all`: run focused or full tests in the activated
  environment.
- `matrix-clean`: remove Python cache by default; with `outputs` or `all`, also
  remove ordinary runtime logs while preserving `tests/fixtures`.
- `matrix-gic-corpus-list`: list imported demanding GIC input files.

Default variables use MATRIX names; the script still maps old `ORACLE_*`
variables to the new names during the transition:

```bash
MATRIX_HOME=/example/local-workspace/MATRIX
MATRIX_VENV=$HOME/.venvs/matrix
MATRIX_CONDA_ENV=matrix_26
MATRIX_PYTHON=python3
MATRIX_AUTO_CREATE_VENV=1
MATRIX_AUTO_INSTALL_RUNTIME_DEPS=1
MATRIX_AUTO_INSTALL_GUI_DEPS=0
MATRIX_INSTALL_GPU_RUNTIME=auto
MATRIX_NEURAL_ENGINE=auto
MATRIX_NEURAL_ENGINE_VALIDATE=1
MATRIX_RUNTIME_DEPS="numpy scipy matplotlib pandas sympy pytest rdkit"
MATRIX_GUI_DEPS="PySide6 pytest-qt 'reportlab>=4.0'"
```

Keymaker is the orchestration surface of this same installation. It must not
have a separate checkout, virtualenv or configuration directory. Both
`matrix-keymaker` (terminal orchestration) and `matrix-keymaker-app` (web
presentation) are installed by `matrix-build` from `MATRIX_HOME` into
`MATRIX_VENV`; the shell helpers deliberately invoke their Python modules with
that active interpreter. The runtime doctor fails if either launcher points to
another interpreter or to the wrong Keymaker surface.
`matrix-build` installs FMM and electronic-structure extras on every qualified
node, while Torch/GPU extras are installed only when the capability profile
reports a GPU/Neural Engine or on Apple Silicon. Set
`MATRIX_INSTALL_GPU_RUNTIME=1` or `0` only as an explicit deployment override.

Dense Hermitian diagonalization is routed through
`matrix_numerics.diagonalizer`. The default policy uses SciPy/NumPy on CPU and can
use CuPy or PyTorch GPU backends when they are already installed in the active
environment. GPU packages are not installed by `matrix-set` because the correct
wheel depends on the local hardware and driver stack.

On Apple Silicon, the capability profile also records the Apple Neural Engine.
Core ML inference can use it through the shared runtime policy, while scientific
linear algebra remains on the validated CPU/GPU paths described in
`MATRIX_HARDWARE_BACKENDS.md`.

`matrix-runtime-set` also discovers Homebrew's versioned
`/opt/homebrew/opt/gcc/bin/gfortran-*` executable and exports it as `FC` when a
plain `gfortran` command is absent. This keeps the vendored GICForge reference
backend available on ARM64 without requiring a global symlink. MORPHEUS PDF
delivery accepts either `pdflatex` or the portable `tectonic` compiler and
falls back to Tectonic when a discovered pdfLaTeX installation is incomplete.

Useful controls:

```bash
MATRIX_DIAGONALIZER_BACKEND=auto
MATRIX_DIAGONALIZER_GPU_MIN_SIZE=128
MATRIX_DIAGONALIZER_STRICT_GPU=0
```

Molden is an optional external viewer for the Electronic Spectroscopy GUI. On
macOS it needs a Molden executable in `PATH` and XQuartz for the X11 display.
`matrix-run-check` reports both conditions, but it does not install XQuartz
because the macOS package installer requires an interactive administrator
password.

Set `MATRIX_AUTO_CREATE_VENV=0` to prevent `matrix-set` from creating a
virtualenv. Set `MATRIX_AUTO_INSTALL_RUNTIME_DEPS=0` to prevent automatic
runtime dependency installation. RDKit is part of the runtime dependency set
because ORACLE import uses it for SMILES imports.

Set `MATRIX_AUTO_INSTALL_GUI_DEPS=1` before `matrix-set` only when automatic
GUI dependency installation is desired. For routine development, explicit
dependency installation is safer:

```bash
matrix-install-runtime-deps
matrix-install-gui-deps
```

To make the commands permanent in bash, add only this line to `~/.bashrc`:

```bash
source /example/local-workspace/MATRIX/scripts/matrix_env.sh
```

For zsh, put the same line in `~/.zshrc`.

Legacy `oracle-set`, `oracle-run`, `oracle-test-all` and `scripts/oracle_env.sh`
remain wrappers for existing shells, but new documentation should use the
MATRIX names.

## Host capability inventory

The source checkout and the availability of an external scientific program
are separate facts. Every MATRIX component is present in the shared monorepo,
while a QM executable or an architecture-specific native backend may be
available only on a particular machine.

The supported workstation inventory currently includes:

- the local development machine;
- `ORACLE`, a Linux execution node;
- `MAC-STUDIO`, an ARM64 macOS execution node.

Each remote entry pins its own checkout, runtime and platform contract. A
representative profile is:

```json
{
  "name": "ORACLE",
  "host": "oracle.example.invalid",
  "remote_root": "~/MATRIX",
  "qm_root": "~/matrix",
  "runtime_venv": "~/.venvs/matrix",
  "runtime_config_dir": "~/.config/matrix",
  "expected_operating_system": "linux",
  "expected_architecture": "x86_64",
  "expected_python_abi": "cpython-311"
}
```

Legacy profiles using a final `MATRIX-keymaker`, `.venvs/matrix-keymaker` or
`.config/matrix-keymaker` component are migrated on read to the corresponding
MATRIX path. New Keymaker-only deployments are rejected by the environment
contract.

MAC-STUDIO uses the same fields with `mac-studio.example.invalid`, `macos`, `arm64`
and its own observed ABI. Old profiles remain readable; an omitted expected
field is deliberately unpinned and should be filled before production use.
`runtime_config_dir` supplies machine-local QM executable paths,
`remote_root` identifies the exact source commit being executed, and
`qm_root` identifies the operational QM job service and spool. The generated
shell exports these independently as `MATRIX_REMOTE_ROOT` and
`MATRIX_REMOTE_QM_ROOT`.
After activating the declared virtualenv and configuration, Keymaker restores
that checkout as `MATRIX_HOME` so a generated environment cannot silently
redirect a job to another clone.

Do not infer the Linux architecture or an installed QM program from the host
name. The static Keymaker package contract is
`matrix.package-capability-registry.v1`; runtime discovery combines it with
the programs and remote engine candidates recorded in `environment.json`.
Remote availability must still be confirmed by a health probe before
submission. The qualified snapshot records the operating system,
`platform.machine()`, Python, MATRIX commit, compiler/runtime ABI, external
executable version and resource limits. See
`MATRIX_PACKAGE_CAPABILITY_REGISTRY.md` and
`MATRIX_MULTI_HOST_EXECUTION.md`.

Refresh is explicit and covers every enabled remote in the profile:

```bash
matrix-keymaker --project-root /path/to/project --refresh-hosts
```

Keymaker does not infer reachability from configuration and does not contact a
remote merely because the application was opened.

All nodes executing one workflow must use the same MATRIX commit and artifact
schema versions. Their Python ABI need not match the Keymaker workstation:
each node must instead match the ABI pinned in its own remote profile. Build
native extensions and wheelhouses independently for each
`(operating system, architecture, Python ABI)` tuple; never copy `.so`,
`.dylib` or architecture-specific wheels between ORACLE and MAC-STUDIO.
