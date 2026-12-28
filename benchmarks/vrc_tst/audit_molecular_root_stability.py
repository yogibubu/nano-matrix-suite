"""Check internal stability of the final saved molecular determinant.

Uses native PySCF stability and MATRIX's exact canonical response map. This
read-only audit never follows an instability or changes a root/checkpoint.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stdout,redirect_stderr
import json
import multiprocessing
from pathlib import Path
from two_molecular_reactions import host_identity


def point(directory):
    import numpy as np
    from pyscf import lib,scf,mcpdft
    from matrix_core import atomic_json_write,sha256_file
    from matrix_pyscf.reference_replay import _load_checkpoint_molecule
    from matrix_pyscf.reference_precision import verify_reference_force_precision
    from matrix_pyscf.reference_stability import qualify_internal_reference
    from matrix_pyscf.single_hole_reference import canonical_single_orbital_reference,restore_single_hole_ci
    directory=Path(directory);packet=directory/'result.json';checkpoint=directory/'reference.chk'
    output=directory/'final_stability.json'
    identity=dict(result_sha256=sha256_file(packet),checkpoint_sha256=sha256_file(checkpoint))
    if output.exists():
        prior=json.loads(output.read_text())
        if prior['inputs']!=identity:
            raise ValueError('final stability audit belongs to another determinant')
        return prior
    with (directory/'final_stability.log').open('a') as log,redirect_stdout(log),redirect_stderr(log):
        lib.num_threads(1)
        record=json.loads(packet.read_text());result=record['result'];job=record['input']
        verify_reference_force_precision(result['reference_force_precision'])
        mol=_load_checkpoint_molecule(checkpoint);mol.verbose=3;mol.max_memory=12000
        mf=scf.ROHF(mol) if mol.spin else scf.RHF(mol)
        ncas=int(lib.chkfile.load(str(checkpoint),'mcscf/ncas'))
        electrons=tuple(map(int,lib.chkfile.load(str(checkpoint),'mcscf/nelecas')))
        mc=mcpdft.CASSCF(mf,job['ontop_functional'],ncas,electrons,
                        grids_level=int(job.get('grids_level',4)))
        mc.chkfile=None;mc.mo_coeff=lib.chkfile.load(str(checkpoint),'mcscf/mo_coeff')
        mc.ci=lib.chkfile.load(str(checkpoint),'mcscf/ci')
        if mc.ci is None:
            mc.ci=restore_single_hole_ci(lib.chkfile.load(str(checkpoint),'mcscf/casdm1')) if ncas==2 else np.ones((1,1))
        mc.e_tot=result['energy_pdft_hartree'];mc.e_mcscf=result['energy_casscf_hartree'];mc.converged=True
        if ncas==2:
            mc,_=canonical_single_orbital_reference(mc)
        if mc.ncas!=1 or sum(mc.nelecas) not in (1,2):
            raise ValueError('the declared molecular reference must be an exact determinant')
        mf.mo_coeff=mc.mo_coeff
        mf.mo_occ=np.zeros(mf.mo_coeff.shape[1]);mf.mo_occ[:mc.ncore]=2
        mf.mo_occ[mc.ncore]=sum(mc.nelecas)
        mf.e_tot=float(mf.energy_tot(dm=mf.make_rdm1()));mf.converged=True
        energy_error=mf.e_tot-result['energy_casscf_hartree']
        if abs(energy_error)>1.e-8:
            raise ValueError('final determinant does not reproduce the saved variational energy')
        norm=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
        if norm>1.e-6:
            raise ValueError('final determinant fails the unchanged orbital-stationarity gate')
        try:
            _,proof=qualify_internal_reference(mf,maximum_refinements=0)
            stable=True;error=None
        except RuntimeError as exc:
            stable=False;error=str(exc);proof=None
        audit=dict(id=job['id'],inputs=identity,internally_stable=stable,
            variational_energy_error_hartree=energy_error,orbital_gradient_norm=norm,
            root_or_checkpoint_changed=False,proof=proof,error=error)
        atomic_json_write(output,audit,allow_nan=False)
        return audit


def run(root):
    from matrix_core import atomic_json_write
    host_identity()
    q=json.loads((root/'root_replay_request.json').read_text())
    paths=[root/'root_followed'/j['id'] for j in q['jobs']]
    if any(not (p/'result.json').exists() for p in paths):
        raise ValueError('complete the exact root replay before its final stability audit')
    results=[];failures=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(point,str(p)):p.name for p in paths}
        for future in as_completed(pending):
            try:results.append(future.result())
            except Exception as exc:failures.append(dict(id=pending[future],error=str(exc)))
            atomic_json_write(root/'final_stability_audit.json',dict(results=results,failures=failures,
                total=len(paths),complete=len(results)+len(failures)==len(paths),
                all_final_determinants_stable=bool(len(results)==len(paths) and all(r['internally_stable'] for r in results))),allow_nan=False)
    if failures or not all(r['internally_stable'] for r in results):
        raise RuntimeError('some final saved determinants fail stability qualification')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    args=parser.parse_args();run(args.root.resolve())
