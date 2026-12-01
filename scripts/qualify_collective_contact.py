"""Small independent physical qualification of the symmetric contact prototype."""
import argparse
import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in (ROOT / "packages").glob("*/src")]
from matrix_trinity.collective_contact import collective_contact_graph


def scalar(gap):
    result = collective_contact_graph([[0.]], [[float(gap)]], [[1.]])
    h = np.array([[0.,1.],[1.,gap]])
    energies, exact = np.linalg.eigh(h)
    overlaps = abs(exact.conj().T @ result.unitary[:,0])**2
    best = int(np.argmax(overlaps))
    return dict(gap_over_coupling=float(gap),
        predicted_graph=float(result.graph[0,0].real),
        closest_exact_projector_infidelity=float(1-overlaps[best]),
        predicted_p_source_strengths=abs(result.unitary[0,:])**2,
        exact_p_source_strengths_energy_order=abs(exact[0,:])**2,
        closest_branch_p_strength_error=float(abs(abs(result.unitary[0,0])**2-abs(exact[0,best])**2)),
        hamiltonian_defect_over_coupling=result.diagnostics['hamiltonian_defect_spectral'])


def plain(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,dict): return {k:plain(v) for k,v in value.items()}
    if isinstance(value,list): return [plain(v) for v in value]
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run-regression',action='store_true')
    args=parser.parse_args()
    regression=dict(status='not_run_by_this_invocation')
    if args.run_regression:
        env=os.environ.copy()
        env['PYTHONPATH']=os.pathsep.join(str(p) for p in (ROOT/'packages').glob('*/src'))
        with tempfile.TemporaryDirectory(prefix='contact-qualification-') as temporary:
            junit=Path(temporary)/'regression.xml'
            command=[sys.executable,'-m','pytest','tests/test_matrix_trinity_collective_contact.py',
                     '-q','--junitxml='+str(junit)]
            completed=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True)
            if not junit.exists():
                raise RuntimeError(completed.stdout+completed.stderr)
            suites=list(ET.parse(junit).getroot().iter('testsuite'))
            counts={key:sum(int(s.get(key,0)) for s in suites)
                    for key in ('tests','failures','errors','skipped')}
            regression=dict(status='passed' if completed.returncode==0 else 'failed',
                command='python -m pytest tests/test_matrix_trinity_collective_contact.py -q',
                return_code=completed.returncode,**counts)
    scan=[scalar(t) for t in np.linspace(-8.,8.,401)]
    cancellation=scalar(-np.sqrt(-2+np.sqrt(68.)))
    worst_overlap=max(scan,key=lambda x:x['closest_exact_projector_infidelity'])
    worst_strength=max(scan,key=lambda x:x['closest_branch_p_strength_error'])
    sources=['packages/matrix-trinity/src/matrix_trinity/'+name for name in
             ['collective_contact.py','collective_gram.py','collective_subspaces.py']]
    sources+=['tests/test_matrix_trinity_collective_contact.py','scripts/qualify_collective_contact.py']
    data=dict(schema='matrix.trinity.collective_contact_qualification.v1',
        software=dict(python=platform.python_version(),numpy=np.__version__,
                      git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                      source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}),
        reference='independent numpy.linalg.eigh of physical two-state H; not used by closure',
        regression=regression,
        physical_qualification=dict(status='not_qualified',
            reason='large intermediate-coupling projector errors and artificial zero of borrowed intensity',
            eigenstate_matching='best overlap with either exact eigenstate, to avoid label-order artefacts',
            source='fixed external initial state with transition operator to the P basis state only',
            scan_count=401,scan_gap_over_coupling=[-8.,8.],
            worst_closest_projector=worst_overlap,worst_closest_branch_strength=worst_strength,
            artificial_cancellation=cancellation,
            representative_points=[scalar(t) for t in [-3.,-1.,0.,1.,3.]]),
        production_change=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(plain(data),indent=2,allow_nan=False)+'\n')
    print(json.dumps(plain(data['physical_qualification']),indent=2))


if __name__=='__main__':
    main()
