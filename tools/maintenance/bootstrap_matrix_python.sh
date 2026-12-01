#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${MATRIX_VENV:-${HOME}/.venvs/matrix}"
PYTHON="${VENV}/bin/python"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)
    LOCK="${ROOT}/config/python/matrix-arm64-py312.lock"
    REQUIRED_MINOR=12
    ;;
  Linux-x86_64)
    LOCK="${ROOT}/config/python/matrix-linux-x86_64-py311.lock"
    REQUIRED_MINOR=11
    ;;
  *)
    echo "Unsupported MATRIX Python platform: $(uname -s) $(uname -m)" >&2
    exit 2
    ;;
esac

if [[ ! -x "${PYTHON}" ]]; then
  for candidate in "${MATRIX_PYTHON:-}" \
    "${HOME}/miniforge3/bin/python3" \
    "/opt/homebrew/Caskroom/miniforge/base/envs/matrix_26/bin/python3" \
    "$(command -v python3 || true)"; do
    if [[ -x "${candidate}" ]] && "${candidate}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, ${REQUIRED_MINOR}) else 1)" 2>/dev/null; then
      mkdir -p "$(dirname "${PYTHON}")"
      "${candidate}" -m venv "${VENV}"
      break
    fi
  done
fi

if [[ ! -x "${PYTHON}" ]]; then
  echo "No supported Python found for $(uname -s) $(uname -m)." >&2
  exit 2
fi
"${PYTHON}" -m pip install --upgrade pip setuptools
"${PYTHON}" -m pip install -r "${LOCK}"
echo "MATRIX Python ready: ${PYTHON} ($(${PYTHON} --version))"
