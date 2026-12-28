#!/usr/bin/env python3
"""Read existing native Fock arrays only; never run an electronic backend."""
import argparse
from pathlib import Path
import json

import numpy as np
from matrix_gaussian.scf_checkpoint import read_gaussian_binary_arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory', type=Path)
    args = p.parse_args(); root = args.run_directory
    arrays = {}; sources = {}
    for folder in ['reference_isolated', 'references', 'direct_exports']:
        base = root/folder
        if not base.exists():
            continue
        for source in base.rglob('reference.faf'):
            name = 'vacuum' if folder == 'reference_isolated' else source.parent.name
            data = read_gaussian_binary_arrays(source, labels=['ALPHA FOCK MATRIX'])
            arrays[name] = data['ALPHA FOCK MATRIX'].values
            sources[name] = str(source)
    target = root/'audit_fock'; target.mkdir(exist_ok=True)
    np.savez_compressed(target/'native_focks.npz', **arrays)
    (target/'sources.json').write_text(json.dumps(sources, indent=2)+'\n')
    print(json.dumps({'exported':list(arrays), 'new_electronic_jobs':0}), flush=True)


if __name__ == '__main__':
    main()
