"""Independent finite-difference scale and protected-jet checks, fitted PES only."""
from pathlib import Path
import json,socket,shutil
import numpy as np
import qualify_native_eckart_closure as candidate
import fit_oh_ch4_local_native_partition as oh
import qualify_oh_ch4_local_native_rates as comparison
from matrix_chem import BOHR_TO_ANGSTROM


def run(case):
    model,raw,_,_=candidate.build(case)
    owner=candidate.oh if case=='OH_CH4' else candidate.nh
    root=oh.ROOT/'docs/reports/native_eckart_closure_20261026'/case
    reference=root/'complete_rate_comparison.json'
    if not reference.exists():raise ValueError('complete primary qualification required')
    path=json.loads((oh.SOURCE/case/'path.json').read_text())
    refs=json.loads((oh.SOURCE/case/'references.json').read_text());e0=refs['reactant_energy_kcal']/oh.EH_KCAL
    energy_errors=[];protected=[]
    for row in path['points']+path['rejected_fields']:
        xyz=np.asarray(row['xyz_A']);s=model.progress.value(xyz)
        if not model.base.positions[0]<s<model.base.positions[-1]:continue
        p=model(xyz);energy_errors.append(abs((p.energy_hartree-e0)*oh.CM_PER_HARTREE-row['electronic_cm']))
    for arc in (-.5,-.15,-.05,.15,.5):
        packet=dict(np.load(owner.FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'));xyz=packet['xyz']
        field=next(f for f in model.base.fields if hasattr(f,'kernel')
                   and np.max(abs(f.kernel.reference-xyz))<1e-9)
        _,j,h=field.kernel.value(xyz);n=j.shape[1]
        rigid=candidate.eckart_rigid_constraint_rows(xyz,owner.MASS)
        a=np.linalg.solve(np.vstack((j.T,rigid)),np.vstack((np.eye(n),np.zeros((6,n)))))
        b=-np.einsum('ia,ajk,jb,kc->ibc',a,h.transpose(2,0,1),a,a,optimize=True)
        p=model(xyz);dg=p.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM-packet['gradient']
        dh=p.hessian_hartree_per_bohr2/BOHR_TO_ANGSTROM**2-packet['hessian']
        protected.append(dict(arc=arc,gradient_residual=float(np.max(abs(a.T@dg))),
            Hessian_residual=float(np.max(abs(a.T@dh@a+np.einsum('i,iab->ab',dg,b))))))
    if max(energy_errors)>1e-5 or max(max(p['gradient_residual'],p['Hessian_residual']) for p in protected)>1e-8:
        raise ValueError('completed scalar source constraints not preserved')
    result=dict(existing_IRC_energy_maximum_error_cm=max(energy_errors),protected_intrinsic_jets=protected,
        new_source_observations=0,finite_difference_steps_primary=[.04,.06],finite_difference_steps_control=[.02,.03])
    folder=root/'half_step';folder.mkdir(parents=True,exist_ok=True)
    shutil.copy2(root/'original_PES_complete_rates.json',folder/'original_PES_complete_rates.json')
    # Same Richardson ratio, half of both prescribed displacements. Only the
    # resident scalar is differentiated; no analytical source PES is called.
    original_acquire=comparison.acquire_tiered_anharmonic
    def half_acquire(*args,**kwargs):
        kwargs['steps']*=.5
        return original_acquire(*args,**kwargs)
    comparison.acquire_tiered_anharmonic=half_acquire
    comparison.CASE=case;comparison.MASS=owner.MASS;comparison.FOLDER=folder
    comparison.identity_extra_files=[Path(__file__).resolve(),Path(candidate.__file__).resolve(),
        oh.ROOT/'packages/matrix-smith/src/matrix_smith/eckart_chart.py',
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/irc_energy_completion.py']
    try:
        fields=comparison.acquire_fields(model,raw)
        if fields['failed']:raise ValueError('halved-stencil fields failed')
        comparison.rates()
    finally:comparison.acquire_tiered_anharmonic=original_acquire
    first=json.loads(reference.read_text());second=json.loads((folder/'complete_rate_comparison.json').read_text())
    difference=np.asarray(second['rates']['native_partition'])/first['rates']['native_partition']-1
    result['relative_rate_change_on_halving_steps']=difference.tolist()
    result['maximum_relative_rate_change_on_halving_steps']=float(np.max(abs(difference)))
    result['temperatures_K']=first['temperatures_K']
    (root/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ECKART_VALIDATION',case,result,flush=True)


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
