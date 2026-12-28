"""Freeze saved E/G fit inputs, candidates and numerical owners for review.

The capsule reproduces fitting and field evaluation from saved observations;
it does not contain electronic binary checkpoints or claim fresh QM replay.
"""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
from two_molecular_reactions import host_identity


def bundle(run_root,destination):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    import numpy,scipy,torch,platform
    if destination.exists():raise FileExistsError('refuse to overwrite a frozen fit capsule')
    cases=sorted(p.parent.parent for p in run_root.glob('*/final_384/fit_root_followed/endpoints.npz'))
    if not cases:raise ValueError('no completed saved-observation datasets found')
    for root in cases:
        if not (root/'joint_mean_refined/validation.json').exists():
            raise ValueError('mean optimization has no final report; preserve its live checkpoint')
    destination.mkdir(parents=True)
    shutil.copytree(run_root/'joint_runtime',destination/'runtime',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(run_root/'curvilinear_drivers',destination/'coordinate_drivers',ignore=shutil.ignore_patterns('__pycache__','test_*.py'))
    shutil.copytree(run_root/'mean_convergence_drivers',destination/'mean_drivers',ignore=shutil.ignore_patterns('__pycache__'))
    summaries={}
    for root in cases:
        name=root.parent.name;target=destination/'cases'/name;target.mkdir(parents=True)
        shutil.copyfile(run_root/(name+'.json'),target/'case.json')
        for filename in ('complex.xyzin','construction.json','final_stability_audit.json','assembly_manifest.json'):
            if (root/filename).exists():shutil.copyfile(root/filename,target/filename)
        (target/'fit_root_followed').mkdir()
        for filename in ('endpoints.npz','stage.json'):
            shutil.copyfile(root/'fit_root_followed'/filename,target/'fit_root_followed'/filename)
        for variant in ('compact','grouped','double-exponential'):
            (target/'fit_root_followed'/variant).mkdir()
            for filename in ('seed.json','physical_field.json','physical_checkpoint.json','physical_fit.json'):
                shutil.copyfile(root/'fit_root_followed'/variant/filename,target/'fit_root_followed'/variant/filename)
        for directory in ('common_curvilinear_metric','common_final_fit','joint_mean_fit','joint_mean_refined'):
            shutil.copytree(root/directory,target/directory,ignore=shutil.ignore_patterns('*.log'))
        packets=target/'source_packets';packets.mkdir()
        for source in sorted((root/'root_followed').glob('*/result.json')):
            shutil.copyfile(source,packets/(source.parent.name+'.json'))
        summaries[name]=json.loads((root/'joint_mean_refined/validation.json').read_text())
    report=dict(schema='matrix.vrc.common-fit-capsule.v1',host=host,
        hardware=dict(cpu='Apple M3 Ultra',cpu_cores=32,memory_gib=512),
        versions=dict(python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,torch=torch.__version__),
        cases=summaries,production_capture_authorized=False,
        scope='fit and Cartesian field replay from immutable saved energies and gradients; electronic binary checkpoints remain on compute host')
    atomic_json_write(destination/'status.json',report,allow_nan=False)
    (destination/'README.txt').write_text(
        'Common conservative molecular fit: frozen review capsule\n\n'
        'Read status.json before using any candidate. Production capture is not authorized.\n'
        'manifest.json fingerprints every saved input, model, checkpoint and numerical owner.\n'
        'Electronic binary checkpoints remain on the compute host; no QM rerun is needed\n'
        'to reproduce the fitting observations or serialized field predictions.\n\n'
        'Read-only replay on verified MAC-STUDIO (Python/NumPy/SciPy/Torch versions in status.json):\n'
        '  PYTHONPATH=runtime/src python mean_drivers/replay_saved_capture_fit.py '
        'cases/CASE cases/CASE/joint_mean_refined\n'
        'Replace CASE by a directory name in cases/. The command verifies model identity\n'
        'and compares every saved prediction; it launches no optimization or electronic job.\n\n'
        'Original request paths are retained for provenance. To refit in a new directory,\n'
        'copy only case.json, complex.xyzin, construction.json and fit_root_followed/\n'
        'into a fresh work directory; run coordinate_drivers/refine_common_capture_metric.py\n'
        'for powers -4, -1 and 1, then coordinate_drivers/finalize_common_capture_fit.py.\n'
        'A relocated run generates its own path-bound requests. Never rewrite a frozen request\n'
        'to force checkpoint acceptance. Original completed checkpoints remain unchanged.\n')
    records={str(p.relative_to(destination)):dict(sha256=sha256_file(p),bytes=p.stat().st_size)
             for p in sorted(destination.rglob('*')) if p.is_file()}
    atomic_json_write(destination/'manifest.json',dict(schema='matrix.vrc.fit-capsule-files.v1',files=records),allow_nan=False)
    archive=destination.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:tar.add(destination,arcname=destination.name)
    print(json.dumps(dict(archive=str(archive),sha256=sha256_file(archive),files=len(records),
        bytes=archive.stat().st_size,status=str(destination/'status.json'))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_root',type=Path);parser.add_argument('destination',type=Path)
    args=parser.parse_args();bundle(args.run_root.resolve(),args.destination.resolve())
