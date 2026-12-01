"""The portable C++ wheel must support both declared NumPy ABI generations."""
from pathlib import Path
import tomllib

from packaging.requirements import Requirement
from packaging.version import Version
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT/'packages/matrix-rovib/pyproject.toml').read_text())


@pytest.mark.parametrize('python_version', ['3.11', '3.12', '3.13'])
def test_all_supported_python_versions_build_with_numpy_two_headers(python_version):
    selected = [r for text in PROJECT['build-system']['requires']
                if (r := Requirement(text)).name == 'numpy'
                and (r.marker is None or r.marker.evaluate({'python_version': python_version}))]
    assert len(selected) == 1
    pinned = [s.version for s in selected[0].specifier if s.operator == '==']
    assert len(pinned) == 1 and Version(pinned[0]) >= Version('2.0')


def test_runtime_contract_includes_both_qualified_numpy_generations():
    dependency = next(Requirement(r) for r in PROJECT['project']['dependencies']
                      if Requirement(r).name == 'numpy')
    assert '1.26.4' in dependency.specifier
    assert '2.3.5' in dependency.specifier
