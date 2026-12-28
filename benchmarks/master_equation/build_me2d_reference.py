"""Build unmodified public ME2D and a read-only kernel adapter on Mac Studio."""
from pathlib import Path
import hashlib
import json
import subprocess


def main():
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise SystemExit('Verified Mac Studio required')
    root = Path(__file__).resolve().parents[2]
    source = root / 'external-me2d'
    build = root / 'qualification/me2d'
    build.mkdir(parents=True, exist_ok=True)
    library = source / 'me2d/lib'
    files = [library / (name + '.cc') for name in
             ('extlib', 'funcs', 'mesolver', 'mesingle', 'memulti', 'interface')]
    adapter = Path(__file__).with_name('me2d_kernel_reference.cc')
    command = ['/opt/homebrew/bin/g++-16', '-O2', '-std=c++11', '-fPIC', '-fopenmp',
               '-DNO_ARPACK=1', '-DNO_QUAD=1', '-shared', '-I' + str(library),
               *map(str, files), str(adapter), '-L/opt/homebrew/opt/openblas/lib',
               '-lopenblas', '-o', str(library / 'libme2d.dylib')]
    subprocess.run(command, check=True)
    # Only generated, untracked build products are permitted in the reference checkout.
    if subprocess.check_output(['git', '-C', str(source), 'diff', '--name-only'], text=True):
        raise RuntimeError('Upstream source modifications detected')
    identity = dict(host=host, repository='https://github.com/amatsugi/me2d',
        revision=subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
        scientific_sources_unmodified=True, command=command,
        precision='double; NO_QUAD only affects optional semi-quad CG, unused here',
        blas_integer_bytes=4, arpack_enabled=False,
        compiler=subprocess.check_output([command[0], '--version'], text=True).splitlines()[0],
        source_sha256={str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in files + list(library.glob('*.h'))},
        adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
        library_sha256=hashlib.sha256((library/'libme2d.dylib').read_bytes()).hexdigest())
    (build/'identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    print(json.dumps(dict(host=host, revision=identity['revision'], built=True)), flush=True)


if __name__ == '__main__':
    main()
