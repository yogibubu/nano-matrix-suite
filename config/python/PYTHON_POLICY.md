# MATRIX Python policy

The supported execution runtime for MAC-STUDIO/ARM64 is Python 3.12 or newer;
Linux/x86_64 execution nodes remain supported from Python 3.11.  macOS system Python (`/usr/bin/python3`) is not a MATRIX runtime and
must never be replaced.  Keymaker and all managed nodes must resolve `python3`
from the configured virtual environment (currently `~/.venvs/matrix`).

Keymaker is installed and launched from the same `MATRIX_HOME`, virtualenv and
configuration as MATRIX; a Keymaker-only checkout or runtime is unsupported.
`matrix-keymaker --doctor --json` is the authoritative preflight check. Package
metadata may retain the broader Python 3.11 floor for reusable leaf packages;
the ARM64 deployment lockfile requires Python 3.12+.

Exact third-party environments are frozen separately in
`matrix-arm64-py312.lock` and `matrix-linux-x86_64-py311.lock`. The generated
`host-lock-manifest.json` binds both files by SHA-256 and records the exact
MATRIX package set observed on each host. Release evidence must in turn record
the SHA-256 of that manifest. The bootstrap script selects the lock from the
detected operating system and architecture; MATRIX wheels are installed from
the separately verified architecture-native wheelhouse.
