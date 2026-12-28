"""Frozen molecular TDA reference: compare both preconditioners without SCF."""
from pathlib import Path
from types import SimpleNamespace
import argparse, hashlib, importlib.util, json, platform, shutil, time
import numpy as np


def main():
    if platform.node()!='oracle.sns.it':raise RuntimeError('Run the molecular validation on Oracle')
    from pyscf import lib, tdscf
    from matrix_pyscf.damped_response import PySCFIterativePolarizability
    from matrix_pyscf.tda_operator import native_tda_roots
    parser=argparse.ArgumentParser();parser.add_argument('campaign',type=Path);args=parser.parse_args()
    r=args.campaign.resolve();out=r/'spectral-preconditioner-check';out.mkdir(exist_ok=True)
    frozen=Path('/home/enzo/runs/pyscf-analytic-raman-20261224/parallel-control/cam-b3lyp')
    spec=importlib.util.spec_from_file_location('frozen_reference',r/'frozen_raman_reference.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    ref=json.loads((r/'reference.json').read_text())
    d=out/'reference';d.mkdir(exist_ok=True)
    for name in ('scf.chk','scf.json'):
        source=frozen/'reference'/name;target=d/name
        if not source.exists():raise RuntimeError('The completed SCF reference is missing; do not start a new one')
        if not target.exists():shutil.copy2(source,target)
    started=time.monotonic();print('Restoring completed CAM-B3LYP reference; zero SCF cycles',flush=True)
    parameters=SimpleNamespace(source=r,xc='CAM-B3LYP',threads=4)
    mf=helper.make_reference(parameters,ref['coordinates_angstrom'],d)
    mf.grids.build(with_non0tab=True)
    n=int(np.count_nonzero(mf.mo_occ))*int(np.count_nonzero(mf.mo_occ==0))
    signature=dict(checkpoint_sha256=hashlib.sha256((d/'scf.chk').read_bytes()).hexdigest(),
                   n_excitations=n,laser_nm=ref['laser_nm'],damping_hartree=ref['damping_hartree'])
    cache=out/'native-complete-a.npy';status=out/'native-complete-a.json'
    if cache.exists():
        if json.loads(status.read_text())!=signature:raise RuntimeError('The matrix cache has another reference')
        a=np.load(cache,mmap_mode='r');baseline=PySCFIterativePolarizability(mf,tolerance=1e-9)
        baseline.apply=a.__matmul__
    else:
        print('Assembling the complete native TDA operator from saved orbitals',flush=True)
        baseline=helper.assembled_tda_response(mf,tolerance=1e-9)
        a=baseline.apply.__self__
        np.save(cache,a);status.write_text(json.dumps(signature,indent=2)+'\n')
    print('Native complete matrix ready',a.shape,flush=True)
    td=tdscf.TDA(mf);td.nstates=3;td.conv_tol=1e-3;td.max_cycle=100;td.chkfile=None
    td.gen_vind=lambda mean_field:(lambda x:np.asarray(x)@a.T,np.diag(a).copy())
    energies,xy=native_tda_roots(td)
    if not np.all(td.converged):raise RuntimeError('The reference Ritz estimates did not converge')
    vectors=np.stack([x.ravel()*np.sqrt(2) for x,_ in xy],axis=1)
    np.savez(out/'ritz.npz',energies=energies,vectors=vectors)
    controls={};tensors={}
    for label,model in (
        ('diagonal',baseline),
        ('spectral',PySCFIterativePolarizability(mf,tolerance=1e-9,
                     ritz_energies=energies,ritz_vectors=vectors))):
        model.apply=a.__matmul__
        count=[0];original=model.apply
        def counted(x):
            count[0]+=1
            return original(x)
        model.apply=counted
        stamp=time.monotonic()
        alpha=model.tensor(laser_nm=ref['laser_nm'],damping_hartree=ref['damping_hartree'])
        tensors[label]=alpha
        controls[label]=dict(diagnostics=model.diagnostics,iterations=sum(x['iterations'] for x in model.diagnostics),
                             matvecs=count[0],seconds=time.monotonic()-stamp)
        print(label,controls[label]['iterations'],controls[label]['matvecs'],flush=True)
    with np.load(frozen/'reference/field-response.npz') as data:expected=data['alpha']
    error=float(np.linalg.norm(tensors['spectral']-tensors['diagonal'])/np.linalg.norm(tensors['diagonal']))
    frozen_error=float(np.linalg.norm(tensors['spectral']-expected)/np.linalg.norm(expected))
    result=dict(scope='Same full molecular operator, saved orbitals, laser and damping; no SCF or truncation',
                signature=signature,controls=controls,relative_tensor_difference=error,
                relative_frozen_reference_difference=frozen_error,passed=error<1e-8 and frozen_error<1e-8,
                scf_cycles=0,elapsed_seconds=time.monotonic()-started)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    if not result['passed']:raise RuntimeError('Preconditioned response differs from the frozen reference')


if __name__=='__main__':main()
