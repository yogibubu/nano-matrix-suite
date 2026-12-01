# Source this file from bash or zsh to install MATRIX shell helpers.
#
# Example:
#   export MATRIX_HOME="$HOME/Documents/git/software/nano-MATRIX"
#   source "$MATRIX_HOME/scripts/matrix_env.sh"
#   matrix-set

if [ -n "${BASH_SOURCE:-}" ]; then
    _matrix_env_file="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
    # Keep zsh's ``%x`` expansion behind eval so bash can parse this shared
    # helper without treating the zsh-only modifier as shell syntax.
    eval '_matrix_env_file="${(%):-%x}"'
else
    _matrix_env_file="$0"
fi

_matrix_env_dir="$(cd "$(dirname "$_matrix_env_file")/.." 2>/dev/null && pwd)"

_matrix_home_preconfigured="${MATRIX_HOME+x}"
_matrix_venv_preconfigured="${MATRIX_VENV+x}"

export MATRIX_HOME="${MATRIX_HOME:-${ORACLE_HOME:-${_matrix_env_dir:-$HOME/Documents/git/software/nano-MATRIX}}}"
export MATRIX_HOME_LOCKED="${MATRIX_HOME_LOCKED:-0}"
export MATRIX_VENV="${MATRIX_VENV:-${ORACLE_VENV:-$HOME/.venvs/matrix}}"
export MATRIX_CONDA_ENV="${MATRIX_CONDA_ENV:-${ORACLE_CONDA_ENV:-matrix_26}}"
export MATRIX_PYTHON="${MATRIX_PYTHON:-${ORACLE_PYTHON:-python3}}"
export MATRIX_AUTO_CREATE_VENV="${MATRIX_AUTO_CREATE_VENV:-${ORACLE_AUTO_CREATE_VENV:-1}}"
export MATRIX_AUTO_INSTALL_RUNTIME_DEPS="${MATRIX_AUTO_INSTALL_RUNTIME_DEPS:-${ORACLE_AUTO_INSTALL_RUNTIME_DEPS:-0}}"
export MATRIX_AUTO_INSTALL_GUI_DEPS="${MATRIX_AUTO_INSTALL_GUI_DEPS:-${ORACLE_AUTO_INSTALL_GUI_DEPS:-0}}"
if [ -z "${MATRIX_RUNTIME_DEPS+x}" ]; then
    export MATRIX_RUNTIME_DEPS="${ORACLE_RUNTIME_DEPS:-numpy>=1.24,<2.4 scipy autograd matplotlib pandas sympy numba>=0.62,<0.63 pillow networkx>=3.2 jsonschema threadpoolctl pytest ruff build}"
fi
export MATRIX_GUI_DEPS="${MATRIX_GUI_DEPS:-${ORACLE_GUI_DEPS:-PySide6 pytest-qt 'reportlab>=4.0'}}"
export MATRIX_GAUSSIAN_BACKEND="${MATRIX_GAUSSIAN_BACKEND:-gdv}"
export ORACLE_GAUSSIAN_EXE="${ORACLE_GAUSSIAN_EXE:-matrix-gdv}"
export MATRIX_DEVICE="${MATRIX_DEVICE:-auto}"
export MATRIX_INSTALL_GPU_RUNTIME="${MATRIX_INSTALL_GPU_RUNTIME:-auto}"
export MATRIX_GPU_MIN_BATCH="${MATRIX_GPU_MIN_BATCH:-512}"
export MATRIX_GPU_VALIDATE="${MATRIX_GPU_VALIDATE:-1}"
export MATRIX_NEURAL_ENGINE="${MATRIX_NEURAL_ENGINE:-auto}"
export MATRIX_NEURAL_ENGINE_VALIDATE="${MATRIX_NEURAL_ENGINE_VALIDATE:-1}"
export MATRIX_CONFIG_DIR="${MATRIX_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/matrix}"

export ORACLE_HOME="${ORACLE_HOME:-$MATRIX_HOME}"
export ORACLE_VENV="${ORACLE_VENV:-$MATRIX_VENV}"
export ORACLE_CONDA_ENV="${ORACLE_CONDA_ENV:-$MATRIX_CONDA_ENV}"

matrix-package-path() {
    find "$MATRIX_HOME/packages" -mindepth 2 -maxdepth 2 -type d -name src 2>/dev/null \
        | sort \
        | awk '
            BEGIN { first = 1 }
            { printf "%s%s", first ? "" : ":", $0; first = 0 }
            END { print "" }
        '
}

matrix-save-shell-state() {
    if [ "${MATRIX_ENV_ACTIVE:-0}" = "1" ]; then
        return 0
    fi
    export MATRIX_SAVED_CWD="$PWD"
    export MATRIX_SAVED_PATH="${PATH:-}"
    export MATRIX_SAVED_PYTHONPATH="${PYTHONPATH:-}"
    export MATRIX_ENV_ACTIVE=1
}

matrix-ensure-gui-deps() {
    if [ "$MATRIX_AUTO_INSTALL_GUI_DEPS" = "0" ]; then
        return 0
    fi
    python - <<'PY' >/dev/null 2>&1
import matplotlib
import reportlab
import scipy
import PySide6
PY
    if [ $? -eq 0 ]; then
        return 0
    fi
    echo "Dipendenze MATRIX GUI/DVR mancanti: installo $MATRIX_GUI_DEPS..."
    matrix-pip-install-list "$MATRIX_GUI_DEPS"
}

matrix-pip-install-list() {
    _MATRIX_PIP_DEPS="$1" python - <<'PY'
import os
import shlex
import subprocess
import sys

deps = shlex.split(os.environ.get("_MATRIX_PIP_DEPS", ""))
if not deps:
    raise SystemExit(0)
raise SystemExit(subprocess.call([sys.executable, "-m", "pip", "install", *deps]))
PY
}

matrix-create-venv() {
    if [ "$MATRIX_AUTO_CREATE_VENV" = "0" ]; then
        return 1
    fi
    if [ -z "$MATRIX_VENV" ]; then
        echo "MATRIX_VENV non impostato: impossibile creare il virtualenv."
        return 1
    fi
    if ! command -v "$MATRIX_PYTHON" >/dev/null 2>&1; then
        echo "Python per MATRIX non trovato: $MATRIX_PYTHON"
        return 1
    fi
    echo "Creo virtualenv MATRIX: $MATRIX_VENV"
    mkdir -p "$(dirname "$MATRIX_VENV")" || return
    "$MATRIX_PYTHON" -m venv "$MATRIX_VENV"
}

matrix-activate-venv() {
    # Honour an environment that the caller has already selected, including
    # micromamba/conda prefixes that intentionally provide no bin/activate.
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        matrix-prepend-path-once "$VIRTUAL_ENV/bin"
        return 0
    fi
    if [ -n "$MATRIX_VENV" ] && [ -f "$MATRIX_VENV/bin/activate" ]; then
        # shellcheck disable=SC1091
        source "$MATRIX_VENV/bin/activate"
        return 0
    fi
    if [ -n "$MATRIX_VENV" ] && [ -x "$MATRIX_VENV/bin/python" ]; then
        export VIRTUAL_ENV="$MATRIX_VENV"
        matrix-prepend-path-once "$MATRIX_VENV/bin"
        return 0
    fi
    if [ -f "$MATRIX_HOME/.venv/bin/activate" ]; then
        # shellcheck disable=SC1091
        source "$MATRIX_HOME/.venv/bin/activate"
        return 0
    fi
    if matrix-create-venv && [ -f "$MATRIX_VENV/bin/activate" ]; then
        # shellcheck disable=SC1091
        source "$MATRIX_VENV/bin/activate"
        return 0
    fi
    return 1
}

matrix-ensure-runtime-deps() {
    if [ "$MATRIX_AUTO_INSTALL_RUNTIME_DEPS" = "0" ]; then
        return 0
    fi
    python - <<'PY' >/dev/null 2>&1
import sys
raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)
PY
    if [ $? -ne 0 ]; then
        echo "Il runtime compilato MATRIX richiede Python 3.11-3.13 (Numba 0.62)." >&2
        return 1
    fi
    python - <<'PY' >/dev/null 2>&1
import matplotlib
import autograd
import build
import numba
import numpy
import pandas
import PIL
import pytest
import ruff
import scipy
import sympy
PY
    if [ $? -eq 0 ]; then
        return 0
    fi
    echo "Dipendenze MATRIX runtime mancanti: installo $MATRIX_RUNTIME_DEPS..."
    python -m pip install --upgrade pip setuptools wheel || return
    matrix-pip-install-list "$MATRIX_RUNTIME_DEPS"
}

matrix-conda-hook() {
    if ! command -v conda >/dev/null 2>&1; then
        return 1
    fi
    local conda_base
    conda_base="$(conda info --base 2>/dev/null)" || return 1
    if [ -f "$conda_base/etc/profile.d/conda.sh" ]; then
        # shellcheck disable=SC1090
        source "$conda_base/etc/profile.d/conda.sh"
        return 0
    fi
    conda activate --help >/dev/null 2>&1
}

matrix-load-generated-environment() {
    local generated_environment="$MATRIX_CONFIG_DIR/environment.sh"
    local requested_matrix_home="${MATRIX_HOME:-}"
    local requested_matrix_venv="${MATRIX_VENV:-}"
    if [ -f "$generated_environment" ]; then
        # Generated by Keymaker from a reviewable JSON capability profile.
        # shellcheck disable=SC1090
        source "$generated_environment"
    fi
    # An explicitly selected checkout/venv wins over a generated workstation
    # profile. This keeps remote verification and isolated build environments
    # anchored to the checkout that invoked the command.
    if [ "$_matrix_home_preconfigured" = "x" ] && [ -n "$requested_matrix_home" ]; then
        export MATRIX_HOME="$requested_matrix_home"
    fi
    if [ "$_matrix_venv_preconfigured" = "x" ] && [ -n "$requested_matrix_venv" ]; then
        export MATRIX_VENV="$requested_matrix_venv"
    fi
    # When invoked from a checkout, that checkout is the authoritative source
    # unless a caller explicitly locks MATRIX_HOME.  This prevents stale
    # workstation profiles from reinstalling an older mirror.
    if [ "$MATRIX_HOME_LOCKED" != "1" ] && [ -f "$PWD/scripts/matrix_env.sh" ]; then
        export MATRIX_HOME="$PWD"
    fi
}

matrix-prepend-path-once() {
    local entry="$1"
    if [ -z "$entry" ]; then
        return 0
    fi
    case ":${PATH:-}:" in
        *":$entry:"*) ;;
        *) export PATH="$entry${PATH:+:$PATH}" ;;
    esac
}

matrix-prepend-workstation-tool-paths() {
    local entry
    for entry in /opt/homebrew/bin /usr/local/bin /Library/TeX/texbin; do
        if [ -d "$entry" ]; then
            matrix-prepend-path-once "$entry"
        fi
    done
}

matrix-detect-fortran-compiler() {
    if [ -n "${FC:-}" ] && command -v "$FC" >/dev/null 2>&1; then
        return 0
    fi
    if command -v gfortran >/dev/null 2>&1; then
        export FC="$(command -v gfortran)"
        return 0
    fi
    local candidate
    for candidate in /opt/homebrew/opt/gcc/bin/gfortran /opt/homebrew/opt/gcc/bin/gfortran-*; do
        if [ -x "$candidate" ]; then
            export FC="$candidate"
            return 0
        fi
    done
    return 1
}

matrix-runtime-set() {
    matrix-load-generated-environment
    matrix-prepend-workstation-tool-paths
    matrix-detect-fortran-compiler || true
    matrix-save-shell-state
    if matrix-activate-venv; then
        :
    elif matrix-conda-hook && conda env list | awk '{print $1}' | grep -qx "$MATRIX_CONDA_ENV"; then
        conda activate "$MATRIX_CONDA_ENV"
    elif matrix-conda-hook && conda env list | awk '{print $1}' | grep -qx "matrix"; then
        conda activate matrix
    elif matrix-conda-hook && conda env list | awk '{print $1}' | grep -qx "oracle_26"; then
        conda activate oracle_26
    elif matrix-conda-hook && conda env list | awk '{print $1}' | grep -qx "oracle"; then
        conda activate oracle
    else
        echo "Warning: MATRIX environment not found, continuing with current Python."
    fi

    local package_path
    package_path="$(matrix-package-path)"
    if [ -n "$package_path" ]; then
        # The checkout selected by MATRIX_HOME is authoritative.  Prepending
        # its package roots also prevents an editable standalone installation
        # later in PYTHONPATH from shadowing the integrated implementations.
        export PYTHONPATH="$package_path${PYTHONPATH:+:$PYTHONPATH}"
    fi

    matrix-prepend-path-once "$MATRIX_HOME/bin"
    matrix-prepend-path-once "$MATRIX_HOME/scripts"
    matrix-prepend-path-once "$MATRIX_HOME/tools"
    # Runtime dependencies are owned by the individual package metadata.
    # Activating MATRIX must never mutate the environment or reinstall the
    # former monolithic dependency list.  Use matrix-build for an editable
    # source installation or matrix-install-runtime-deps explicitly when
    # maintaining a legacy development environment.
    matrix-ensure-gui-deps || return
}

matrix-keymaker-system-setup() {
    local setup_args
    setup_args=(
        --matrix-home "$MATRIX_HOME"
        --projects-dir "${MATRIX_PROJECTS_DIR:-$HOME/MATRIX-projects}"
        --config-dir "$MATRIX_CONFIG_DIR"
    )
    if [ ! -t 0 ] || [ "${MATRIX_KEYMAKER_NONINTERACTIVE:-0}" = "1" ]; then
        setup_args+=(--non-interactive)
    fi
    python -m matrix_gui.setup_cli "${setup_args[@]}" || return
    matrix-load-generated-environment
    # Apply a repository or executable location changed by the interview to
    # this same shell immediately; matrix-set then stops without a project.
    matrix-runtime-set
}

matrix-gpu-runtime-available() {
    case "${MATRIX_INSTALL_GPU_RUNTIME:-auto}" in
        1|true|yes|on) return 0 ;;
        0|false|no|off) return 1 ;;
    esac
    if [ "${MATRIX_LOCAL_GPU_COUNT:-0}" -gt 0 ] 2>/dev/null \
        || [ "${MATRIX_LOCAL_NEURAL_ENGINE_COUNT:-0}" -gt 0 ] 2>/dev/null
    then
        return 0
    fi
    local system_name="${MATRIX_PLATFORM_SYSTEM:-$(uname -s)}"
    local architecture="${MATRIX_PLATFORM_ARCHITECTURE:-$(uname -m)}"
    [ "$system_name" = "Darwin" ] \
        && { [ "$architecture" = "arm64" ] || [ "$architecture" = "aarch64" ]; }
}

matrix-check-native-build-prerequisites() {
    (
        cd "$MATRIX_HOME" || exit
        python -m tools.build.check_native_build_prerequisites
    )
}

matrix-install-source() {
    matrix-check-native-build-prerequisites || return
    local pip_args=()
    local editable_args=()
    local project_file project_dir project_name project_extras
    local skipped_packages="${MATRIX_SOURCE_SKIP_PACKAGES:-}"
    while IFS= read -r project_file; do
        project_dir="$(dirname "$project_file")"
        project_name="$(basename "$project_dir")"
        case ",${skipped_packages}," in
            *",${project_name},"*) continue ;;
        esac
        project_extras=""
        case "$project_name" in
            matrix-apoc) project_extras="[all]" ;;
            matrix-architect|matrix-zaff) project_extras="[fmm]" ;;
            matrix-mifune|matrix-seraph)
                if matrix-gpu-runtime-available; then
                    project_extras="[gpu]"
                fi
                ;;
        esac
        editable_args+=("-e" "$project_dir$project_extras")
    done < <(find "$MATRIX_HOME/packages" -mindepth 2 -maxdepth 2 -name pyproject.toml -print | sort)
    if [ "${#editable_args[@]}" -eq 0 ]; then
        echo "No MATRIX packages found under $MATRIX_HOME/packages" >&2
        return 1
    fi
    case "${MATRIX_SOURCE_NO_DEPS:-0}" in
        1|true|yes|on) pip_args+=("--no-deps") ;;
    esac
    # Normal installations resolve the monorepo as one distribution set. CI
    # may set MATRIX_SOURCE_NO_DEPS after installing its explicit CPU runtime,
    # which prevents optional accelerator stacks from filling hosted runners.
    python -m pip install "${pip_args[@]}" "${editable_args[@]}"
}

matrix-verify-registry() {
    if ! python -c 'import pytest' >/dev/null 2>&1; then
        echo "pytest is required for the MATRIX package registry check" >&2
        return 1
    fi
    python -m pytest -q "$MATRIX_HOME/tests/test_matrix_package_registry.py"
}

matrix-verify-keymaker-runtime() {
    # The doctor verifies that the CLI and web launcher were installed by the
    # same MATRIX virtualenv and resolve to this checkout.
    python -m matrix_gui.keymaker_cli --doctor --json
}

matrix-build() {
    matrix-runtime-set || return
    python - <<'PY' >/dev/null 2>&1
import PySide6
import reportlab
PY
    if [ $? -ne 0 ]; then
        echo "Installing the graphical runtime required by Keymaker..."
        matrix-pip-install-list "$MATRIX_GUI_DEPS" || return
    fi
    echo "Installing MATRIX packages from $MATRIX_HOME..."
    matrix-install-source || return
    echo "Verifying the integrated MATRIX/Keymaker runtime..."
    matrix-verify-keymaker-runtime || return
    echo "Verifying MATRIX package registry..."
    matrix-verify-registry || return
    matrix-keymaker-system-setup
}

matrix-set() {
    matrix-runtime-set
}

matrix-unset() {
    if [ -n "${VIRTUAL_ENV:-}" ]; then
        case "$VIRTUAL_ENV" in
            "$MATRIX_VENV"|"$MATRIX_HOME/.venv")
                if command -v deactivate >/dev/null 2>&1; then
                    deactivate
                fi
                ;;
        esac
    fi

    if [ -n "${CONDA_DEFAULT_ENV:-}" ] \
        && { [ "$CONDA_DEFAULT_ENV" = "$MATRIX_CONDA_ENV" ] || [ "$CONDA_DEFAULT_ENV" = "matrix" ]; } \
        && command -v conda >/dev/null 2>&1
    then
        conda deactivate
    fi

    if [ "${MATRIX_ENV_ACTIVE:-0}" = "1" ]; then
        export PATH="${MATRIX_SAVED_PATH:-$PATH}"
        if [ -n "${MATRIX_SAVED_PYTHONPATH+x}" ]; then
            if [ -n "$MATRIX_SAVED_PYTHONPATH" ]; then
                export PYTHONPATH="$MATRIX_SAVED_PYTHONPATH"
            else
                unset PYTHONPATH
            fi
        fi
        if [ -n "${MATRIX_SAVED_CWD:-}" ] && [ -d "$MATRIX_SAVED_CWD" ]; then
            cd "$MATRIX_SAVED_CWD" || return
        fi
    fi

    unset MATRIX_SAVED_CWD
    unset MATRIX_SAVED_PATH
    unset MATRIX_SAVED_PYTHONPATH
    unset MATRIX_ENV_ACTIVE
}

matrix-cli() {
    matrix-runtime-set || return
    python -m matrix_gui.keymaker_cli \
        --projects-dir "${MATRIX_PROJECTS_DIR:-$PWD}" --command "$@"
}

matrix-keymaker() {
    matrix-runtime-set || return
    python -m matrix_gui.keymaker_cli "$@"
}

matrix-dispatch-command() {
    local installed_matrix
    installed_matrix="$(command -v matrix 2>/dev/null || true)"
    if [ -n "$installed_matrix" ]; then
        "$installed_matrix" "$@"
    else
        # A source checkout exposes matrix_cli through the package src paths
        # installed by matrix-runtime-set, even before editable installation.
        python -m matrix_cli "$@"
    fi
}

matrix-dispatch() {
    matrix-runtime-set || return
    matrix-dispatch-command "$@"
}

matrix-gui() {
    matrix-runtime-set || return
    python -m matrix_gui.app \
        --keymaker \
        --workdir "${MATRIX_PROJECTS_DIR:-$PWD}" \
        "$@"
}

matrix-keymaker-app-command() {
    # Keymaker is MATRIX's orchestrator, not a separately deployed program.
    # Always launch it with the Python selected by matrix-runtime-set so a
    # stale executable elsewhere in PATH can never redirect the application.
    python -m matrix_gui.web_app "$@"
}

matrix-app() {
    matrix-runtime-set || return
    matrix-keymaker-app-command --base-dir "${MATRIX_PROJECTS_DIR:-$PWD}" "$@"
}

matrix-install-app() {
    "$MATRIX_HOME/scripts/install_keymaker_app.sh" "$@"
}

matrix-run() {
    if [ "${MATRIX_KEYMAKER_FRONTEND:-web}" = "qt" ]; then
        matrix-gui "$@"
    else
        matrix-app "$@"
    fi
}

matrix-run-bg() {
    matrix-runtime-set || return
    local log="${MATRIX_RUN_LOG:-$MATRIX_HOME/logs/keymaker-app.log}"
    mkdir -p "$(dirname "$log")"
    if [ "${MATRIX_KEYMAKER_FRONTEND:-web}" = "qt" ]; then
        local installed_matrix
        installed_matrix="$(command -v matrix 2>/dev/null || true)"
        if [ -n "$installed_matrix" ]; then
            nohup "$installed_matrix" gui --keymaker \
                --workdir "${MATRIX_PROJECTS_DIR:-$PWD}" "$@" > "$log" 2>&1 &
        else
            nohup python -m matrix_cli gui --keymaker \
                --workdir "${MATRIX_PROJECTS_DIR:-$PWD}" "$@" > "$log" 2>&1 &
        fi
    else
        nohup python -m matrix_gui.web_app \
            --base-dir "${MATRIX_PROJECTS_DIR:-$PWD}" "$@" > "$log" 2>&1 &
    fi
    echo "KEYMAKER avviato. PID: $! Log: $log"
}

matrix-test() {
    matrix-runtime-set || return
    if [ -z "$1" ]; then
        echo "Usage: matrix-test <test_script.py>"
        return 1
    fi
    python "$1"
}

matrix-test-all() {
    matrix-runtime-set || return
    python -m pytest "$MATRIX_HOME/tests" "$MATRIX_HOME/packages"
}

matrix-format() {
    matrix-runtime-set || return
    python -m ruff format packages tests tools \
        --exclude 'packages/matrix-morpheus/src/matrix_morpheus/legacy/**' \
        --exclude 'packages/matrix-rovib/src/matrix_rovib/vendor/**' \
        --exclude 'packages/matrix-chem/src/matrix_chem/average_atomic_masses.py' \
        --exclude 'packages/matrix-chem/src/matrix_chem/isotopes_table.py' \
        --exclude 'packages/matrix-chem/src/matrix_chem/topology/*_radii.py' \
        --exclude 'packages/matrix-chem/src/matrix_chem/topology/electronegativity.py' \
        --exclude 'packages/matrix-chem/src/matrix_chem/topology/elements.py' \
        --exclude 'packages/matrix-chem/src/matrix_chem/topology/polarizability.py' \
        --exclude 'packages/matrix-chem/src/matrix_chem/physical_constants.py' \
        --force-exclude "$@"
}

matrix-run-check() {
    matrix-runtime-set || return
    python - <<'PY'
import importlib

mods = ["matrix_core", "numpy", "scipy", "matplotlib", "pandas", "sympy", "PIL", "pytest", "ruff", "build", "PySide6", "trexio"]
ok = True
for name in mods:
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "n/a")
        print(f"[OK] {name} {version}")
    except Exception as exc:
        ok = False
        print(f"[FAIL] {name}: {exc}")
if ok:
    print("MATRIX runtime check: OK")
else:
    raise SystemExit(1)
PY
    local runtime_status=$?
    if [ "$runtime_status" -ne 0 ]; then
        return "$runtime_status"
    fi
    python - <<'PY'
from matrix_chem import native_topology_build_info
from matrix_mifune import native_mifune_build_info
from matrix_zaff import native_zaff_build_info

native_backends = (
    ("matrix_chem._chem_native", native_topology_build_info()),
    ("matrix_mifune._mifune_native", native_mifune_build_info()),
    ("matrix_zaff._zaff_native", native_zaff_build_info()),
)
missing = []
for name, info in native_backends:
    if info.get("available"):
        architecture = info.get("architecture", "unknown")
        compiler = info.get("compiler", "unknown")
        print(f"[OK] {name} ({architecture}, {compiler})")
    else:
        missing.append(name)
        print(f"[WARN] {name}: native extension not built; Python fallback is active")
if missing:
    print("[ACTION] Run matrix-build to compile the editable native extensions.")
PY
    if command -v molden >/dev/null 2>&1; then
        echo "[OK] molden $(molden -h 2>/dev/null | awk 'NR==1 {print $1}')"
    else
        echo "[WARN] molden: not found in PATH"
    fi
    if [ "$(uname -s 2>/dev/null)" = "Darwin" ]; then
        if [ -d /Applications/Utilities/XQuartz.app ]; then
            echo "[OK] XQuartz installed"
        else
            echo "[WARN] XQuartz missing: Molden GUI windows require XQuartz on macOS"
        fi
    fi
    if command -v "$ORACLE_GAUSSIAN_EXE" >/dev/null 2>&1; then
        echo "[OK] GDV backend $ORACLE_GAUSSIAN_EXE"
    else
        echo "[WARN] GDV backend not found: $ORACLE_GAUSSIAN_EXE"
    fi
}

matrix-install-gui-deps() {
    MATRIX_AUTO_INSTALL_GUI_DEPS=0 matrix-runtime-set || return
    matrix-pip-install-list "$MATRIX_GUI_DEPS"
}

matrix-install-runtime-deps() {
    MATRIX_AUTO_INSTALL_RUNTIME_DEPS=0 matrix-runtime-set || return
    python -m pip install --upgrade pip setuptools wheel || return
    matrix-pip-install-list "$MATRIX_RUNTIME_DEPS"
}

matrix-clean() {
    if [ "$1" = "outputs" ] || [ "$1" = "all" ]; then
        echo "Cleaning MATRIX output files outside tests/fixtures (.log .out .err)..."
        find . -path "./tests/fixtures" -prune -o -type f \
            \( -name "*.log" -o -name "*.out" -o -name "*.err" \) -delete
    else
        echo "Cleaning Python cache only..."
    fi

    find . -type d -name "__pycache__" -prune -exec rm -rf {} +
    find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete

    echo "Done."
}

matrix-gic-corpus-list() {
    matrix-cli gicforge corpus --format paths --suffix .inp "$@"
}

matrix-gic-corpus-summary() {
    matrix-cli gicforge corpus "$@"
}

matrix-gic-corpus-audit() {
    matrix-cli gicforge corpus-audit "$@"
}

oracle-package-path() { matrix-package-path "$@"; }
oracle-save-shell-state() { matrix-save-shell-state "$@"; }
oracle-ensure-gui-deps() { matrix-ensure-gui-deps "$@"; }
oracle-pip-install-list() { matrix-pip-install-list "$@"; }
oracle-create-venv() { matrix-create-venv "$@"; }
oracle-activate-venv() { matrix-activate-venv "$@"; }
oracle-ensure-runtime-deps() { matrix-ensure-runtime-deps "$@"; }
oracle-conda-hook() { matrix-conda-hook "$@"; }
oracle-set() { matrix-set "$@"; }
oracle-build() { matrix-build "$@"; }
oracle-unset() { matrix-unset "$@"; }
oracle-cli() { matrix-cli "$@"; }
oracle-run() { matrix-run "$@"; }
oracle-run-bg() { matrix-run-bg "$@"; }
oracle-test() { matrix-test "$@"; }
oracle-test-all() { matrix-test-all "$@"; }
oracle-format() { matrix-format "$@"; }
oracle-run-check() { matrix-run-check "$@"; }
oracle-install-gui-deps() { matrix-install-gui-deps "$@"; }
oracle-install-runtime-deps() { matrix-install-runtime-deps "$@"; }
oracle-clean() { matrix-clean "$@"; }
oracle-gic-corpus-list() { matrix-gic-corpus-list "$@"; }
oracle-gic-corpus-summary() { matrix-gic-corpus-summary "$@"; }
oracle-gic-corpus-audit() { matrix-gic-corpus-audit "$@"; }

unset _matrix_env_file
unset _matrix_env_dir
