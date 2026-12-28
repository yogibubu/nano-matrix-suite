"""Recomplete frozen selected fields with the approved acquired parent knots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
from two_molecular_reactions import host_identity


def run(previous, output, reference_root):
    host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from compare_radial_gram_capture import run as validate
    output.mkdir(parents=True,exist_ok=True)
    proof=output/'reference_regression'
    if not proof.exists():
        shutil.copytree(reference_root/'reference_regression',proof,symlinks=True)
        (proof/'pair_runtime').unlink();(proof/'pair_runtime').symlink_to(output/'runtime/src')
    with (proof/'current_runtime.log').open('w') as log:
        subprocess.run([sys.executable,str(proof/'validate_corrected_pair.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
    def case(name):
        source=Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans'
        parent=previous/name/'selected_parent_field.json';selection=previous/name/'selection.json'
        target=output/name;target.mkdir(exist_ok=True)
        atomic_json_write(target/'frozen_selection.json',dict(selection=json.loads(selection.read_text()),
            selection_sha256=sha256_file(selection),parent_sha256=sha256_file(parent),
            coefficients_refitted=False,new_qm_points=0),allow_nan=False)
        try:
            validate(source.parent.parent/(name+'.json'),source,reference_root/name/'baseline/model.json',
                target,proof/'pair_residual_scan_monotone/validation.json',selected_field=parent,
                include_acquired_knots=True)
            status=dict(completed=True,passed=True)
        except RuntimeError as exc:
            status=dict(completed=True,passed=False,error=str(exc))
        atomic_json_write(target/'status.json',status,allow_nan=False)
        print(json.dumps(dict(case=name,**status)),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(case,('h2s_oh','syn_vinyl_alcohol_cn')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('previous','output','reference_root'):p.add_argument(name,type=Path)
    a=p.parse_args();run(*(getattr(a,n).resolve() for n in ('previous','output','reference_root')))
