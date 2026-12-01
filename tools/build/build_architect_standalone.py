#!/usr/bin/env python3
"""Export an immutable ARCHITECT source release with its dependency closure.

Uses committed git objects only, following the existing standalone exporter.
No dirty source, run directories, credentials or manuscript files are exported.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import tomllib


def export(output, revision):
    root = Path(__file__).resolve().parents[2]
    if output.exists():
        raise FileExistsError(output)
    revision = subprocess.check_output(['git', 'rev-parse', revision], cwd=root, text=True).strip()
    queue, components = ['matrix-architect'], {}
    while queue:
        name = queue.pop()
        if name in components:
            continue
        raw = subprocess.check_output(['git', 'show', f'{revision}:packages/{name}/pyproject.toml'], cwd=root)
        project = tomllib.loads(raw.decode())['project']
        components[name] = project['version']
        queue += [re.split(r'[<>=!~\[; ]', d)[0] for d in project.get('dependencies', ())
                  if d.startswith('matrix-')]
    output.mkdir(parents=True)
    paths = [f'packages/{n}' for n in sorted(components)]
    paths += ['LICENSE', 'tests/test_matrix_architect.py']
    with tempfile.TemporaryFile() as stream:
        subprocess.run(['git', 'archive', revision, *paths], cwd=root, stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as archive:
            archive.extractall(output, filter='data')
    version = components['matrix-architect']
    (output/'pyproject.toml').write_text(f'''[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "architect-standalone"
version = "{version}"
description = "Standalone ARCHITECT construction and evaluation of ZAFF force fields"
readme = "README.md"
requires-python = ">=3.11"
license = {{file = "LICENSE"}}
dependencies = ["matrix-architect=={version}"]

[tool.setuptools]
packages = []
''')
    (output/'install.py').write_text('''"""Install all bundled MATRIX sources in one dependency-resolution step."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
record = json.loads((root/'release.json').read_text())
for name, expected in record['source_files'].items():
    with (root/name).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError('Source checksum mismatch: '+name)
projects = [str(root/'packages'/n) for n in record['components']]
subprocess.run([sys.executable, '-m', 'pip', 'install', *projects, str(root)], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
''')
    (output/'README.md').write_text(f'''# ARCHITECT standalone

ARCHITECT constructs, fits and evaluates Zoomable Asymptotically Correct Force
Fields (ZAFF). This standalone source distribution includes the coordinate,
chemical-perception, derivative and numerical dependencies required by the
ARCHITECT command. The complete nano-MATRIX checkout is not required.

## Install

Use Python 3.11 or newer and a C++17 compiler (Apple Command Line Tools on macOS,
or a C++ compiler on Linux). A Fortran compiler enables optional native kernels.
Create an isolated environment, then install all bundled components together:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python install.py
architect --help
```

Installation downloads ordinary Python dependencies and build tools from the
Python package index. The bundled MATRIX components are installed from this
repository. Optional QM programs are separately installed and licensed; their
executables and electronic calculations are not part of this distribution.

## Force-field construction and evaluation

The full command reference and executable examples are in
[the ARCHITECT manual](packages/matrix-architect/README.md). The same analytic
potential supports energy, gradient and Hessian evaluation. Coordinate and
electronic information is retained in the existing XYZIN data format.

```python
from matrix_architect import load_force_field, evaluate_force_field
field = load_force_field("molecule.zaff.json")
point = evaluate_force_field(field, coordinates_angstrom,
                             properties=("energy", "gradient", "hessian"))
```

The caller supplies `coordinates_angstrom` as an N-by-3 array. Energies are in
Hartree; Cartesian derivatives use bohr. Construction requires the input data
appropriate to the requested resolution; a transferable field and a
molecule-specific Hessian fit are distinct operations.

## Verification

```sh
python -m pip install pytest
python -m pytest -q tests/test_matrix_architect.py -k "exppe_analytic_derivatives or double_exponential_conversion or morse_analytic_derivatives or native_sparse_zaff_fit"
```

The release includes a clean-install validation record after qualification.
Tests that require optional electronic programs or external campaign archives
are not prerequisites for these included checks.

## Version, provenance and license

Standalone version: **{version}**. Scientific sources are exported from
nano-MATRIX commit **{revision}**. `release.json` records the bundled component
versions and source checksums. This immutable export uses committed sources;
experimental working-copy changes are not included. The bundled GFN2 package
is a transitive LINK dependency, not a requirement to run GFN2 calculations.

The project is distributed under the BSD 3-Clause license in [LICENSE](LICENSE).
Bundled parameter data retain their original notices and licenses in the
component directories. ARCHITECT is part of nano-MATRIX, developed by Vincenzo
Barone. Please cite the accompanying ZAFF manuscript; bibliographic information
will be updated when its journal identifier is assigned.
''')
    (output/'.gitignore').write_text('.venv/\n__pycache__/\n*.pyc\n*.egg-info/\nbuild/\n')
    (output/'CITATION.cff').write_text(f'''cff-version: 1.2.0
message: "Please cite the ARCHITECT/ZAFF manuscript when using this software."
title: "ARCHITECT standalone: Zoomable Asymptotically Correct Force Fields"
version: "{version}"
date-released: 2026-11-05
authors:
  - family-names: Barone
    given-names: Vincenzo
repository-code: "https://github.com/yogibubu/ARCHITECT-standalone"
license: BSD-3-Clause
''')
    record = dict(schema='matrix.architect.standalone.v1', version=version,
                  scientific_revision=revision, components=components,
                  source_files={str(p.relative_to(output)): hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
                                for p in sorted((output/'packages').rglob('*')) if p.is_file()})
    (output/'release.json').write_text(json.dumps(record, indent=2, sort_keys=True)+'\n')
    print(json.dumps(dict(output=str(output), components=len(components), revision=revision)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--revision', default='HEAD')
    args = parser.parse_args()
    export(args.output.resolve(), args.revision)
