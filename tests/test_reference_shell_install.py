"""Source installation resolves dependencies unless explicitly overridden."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("mode", ["0", "1"])
def test_source_install_dependency_resolution_is_explicit(tmp_path, mode):
    root = Path(__file__).resolve().parents[1]
    shell = shutil.which("bash")
    if shell is None:
        pytest.skip("bash is unavailable")
    script = f"""
source {shlex.quote(str(root / 'scripts/matrix_env.sh'))}
export MATRIX_HOME={shlex.quote(str(root))}
export MATRIX_SOURCE_NO_DEPS={mode}
matrix-check-native-build-prerequisites() {{ return 0; }}
matrix-gpu-runtime-available() {{ return 1; }}
python() {{ printf '%s\\n' "$@"; }}
matrix-install-source
"""
    result = subprocess.run([shell, "-c", script], cwd=tmp_path, env=os.environ.copy(),
                            text=True, capture_output=True, check=True)
    arguments = result.stdout.splitlines()
    assert arguments[:3] == ["-m", "pip", "install"]
    assert ("--no-deps" in arguments) is (mode == "1")
    assert any("nano-matrix-reference/packages/matrix-core" in item for item in arguments)
