"""Launch the explicitly approved pivot-center fit on MAC-STUDIO only.

No electronic acquisition is imported or launched. Immutable input symlinks
reuse the 392 training/32 control observations and completed radial scans.
Run once in a new directory containing runtime/ and drivers/ snapshots.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from two_molecular_reactions import host_identity


def launch(output, source, reference, *, radial_form='exppe'):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    import numpy as np
    output = output.resolve()
    proof = reference/'methanol_verbatim/demonstrated_replay.json'
    generic = reference/'methanol_generic_bindings/report.json'
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        original = source/name/'with_fixed_radial_scans'
        destination = output/name
        destination.mkdir(exist_ok=True)
        for item in ('complex.xyzin', 'construction.json', 'fit_root_followed'):
            target = destination/item
            if not target.exists(): target.symlink_to(original/item)
            if target.resolve() != (original/item).resolve():
                raise ValueError('existing fit input binding changed')
        observations = original/'fit_root_followed/endpoints.npz'
        data = np.load(observations)
        if len(data['held']) != 32 or len(data['xyz']) != 424:
            raise ValueError('expected the approved 392+32 dataset')
        command = [sys.executable, str(output/'drivers/run_approved_demonstrated_fit.py'),
            str(source/(name+'.json')), str(destination),
            '/Users/vincenzobarone/CodexRuns/bane-revision-20261209',
            str(proof), str(generic), '--pivot-centers']
        if radial_form != 'exppe':command.extend(['--radial-form',radial_form])
        manifest = dict(schema='matrix.vrc.pivot-exppe-launch.v1', host=host,
            command=command, observations_sha256=sha256_file(observations),
            training_count=392, control_count=32, control_ids=data['ids'][data['held']].tolist(),
            new_qm_points=0, scientific_protocol='matrix.vrc.pivot-exppe-fit.v1',
            authorization='User approved Exp-PE centers on pivots, existing points, unchanged controls, 2026-12-11')
        request = destination/'launch_request.json'
        if request.exists() and json.loads(request.read_text()) != manifest:
            raise ValueError('immutable launch request changed')
        atomic_json_write(request, manifest, allow_nan=False)
        if (destination/'launch.json').exists():
            print(json.dumps(dict(case=name, preserved_launch=True)), flush=True)
            continue
        environment = dict(os.environ, PYTHONPATH=str(output/'runtime/src'),
            OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
        with (destination/'run.log').open('w') as log:
            process = subprocess.Popen(command, cwd=destination, env=environment,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic_json_write(destination/'launch.json', dict(pid=process.pid, **manifest), allow_nan=False)
        print(json.dumps(dict(case=name, pid=process.pid)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'source', 'reference'): parser.add_argument(name, type=Path)
    parser.add_argument('--radial-form',choices=('exppe','double-exponential'),default='exppe')
    args = parser.parse_args()
    launch(args.output, args.source, args.reference,radial_form=args.radial_form)
