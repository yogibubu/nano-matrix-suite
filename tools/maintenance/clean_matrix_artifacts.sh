#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. The Python implementation is dry-run by default and
# moves explicitly selected generated directories to quarantine with --apply.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec python "${ROOT}/tools/maintenance/clean_matrix_generated.py" --root "${ROOT}" "$@"
