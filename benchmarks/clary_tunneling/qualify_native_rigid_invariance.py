"""Rigid invariance of resident fields and progress, using unchanged source data."""
from pathlib import Path
import json,socket,shutil
import numpy as np
from scipy.spatial.transform import Rotation
import qualify_native_eckart_closure as previous
import fit_oh_ch4_local_native_partition as oh
import qualify_oh_ch4_local_native_rates as comparison
from matrix_architect.eckart_invariant_field import EckartInvariantField,EckartInvariantProgress
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.irc_energy_completion import IRCEnergyCompletion
from matrix_smith.eckart_alignment import EckartAlignment


def build(case):
    resident,raw,_,_=previous.build(case);base=resident.base
    owner=previous.oh if case=='OH_CH4' else previous.nh
    refs=json.loads((oh.SOURCE/case/'references.json').read_text())
    rx=np.asarray(refs['reactant_embedded_xyz_A'])
    if case=='OH_CH4':
        px=np.asarray(json.loads((oh.OUT/'product_geometry_checkpoint.json').read_text())['xyz_angstrom'])
    else:
        px=np.asarray(json.loads((oh.SOURCE/case/'product_references.json').read_text())['product_embedding_xyz_A'])
    geometries=[rx,*[f.kernel.reference for f in base.fields[1:-1]],px]
    path=json.loads((oh.SOURCE/case/'path.json').read_text())
    alignment=EckartAlignment(raw['xyz'],owner.MASS);aligned_path=json.loads(json.dumps(path))
    roots=np.repeat(np.sqrt(owner.MASS),3)
    for row in aligned_path['points']+aligned_path['rejected_fields']:
        x,a,_=alignment.differential(np.asarray(row['xyz_A']))
        row['xyz_A']=x.tolist();row['tangent']=(roots*(a@(np.asarray(row['tangent'])/roots))).tolist()
    definition=base.fields[1].kernel.definition
    aligned_progress=oh.internal_progress(definition,aligned_path,
        [alignment.value(x) for x in geometries],masses=owner.MASS,project_rigid=True)
    progress=EckartInvariantProgress(aligned_progress,raw['xyz'],owner.MASS)
    fields=[EckartInvariantField(f,x,owner.MASS) for f,x in zip(base.fields,geometries)]
    positions=np.array([progress.value(x) for x in geometries])
    partition=NativeFieldPartition(fields,positions,progress)
    e0=refs['reactant_energy_kcal']/oh.EH_KCAL;s=[positions[0]];residual=[0.];retained=[]
    for row in sorted(path['points']+path['rejected_fields'],key=lambda p:p['arc_A_sqrt_amu']):
        xyz=np.asarray(row['xyz_A']);position=progress.value(xyz)
        if not positions[0]<position<positions[-1]:continue
        s.append(position);residual.append(e0+row['electronic_cm']/oh.CM_PER_HARTREE-partition(xyz).energy_hartree)
        retained.append(row)
    s.append(positions[-1]);residual.append(0.)
    protected={float(x):4 if abs(a)<1e-12 else 2 for x,a in zip(positions[1:-1],base.positions[1:-1])}
    model=IRCEnergyCompletion(partition,progress,s,residual,protected_orders=protected)
    return model,resident,raw,retained,e0


def run(case):
    owner=previous.oh if case=='OH_CH4' else previous.nh
    model,resident,raw,rows,e0=build(case)
    folder=oh.ROOT/'docs/reports/native_rigid_invariance_20261026'/case;folder.mkdir(parents=True,exist_ok=True)
    checks=[];derivatives=[]
    for row in rows:
        xyz=np.asarray(row['xyz_A']);p=model(xyz)
        if abs((p.energy_hartree-e0)*oh.CM_PER_HARTREE-row['electronic_cm'])>1e-5:
            raise ValueError('source IRC energy lost')
        for angle in (.02,.3,.9):
            r=Rotation.from_rotvec(np.array([.7,-.4,.2])*angle).as_matrix()
            transformed=xyz@r+np.array([.7,-1.,.3]);q=model(transformed)
            t=np.kron(np.eye(len(xyz)),r.T)
            checks.append(dict(arc=row['arc_A_sqrt_amu'],angle=angle,
                energy_error_cm=float((q.energy_hartree-p.energy_hartree)*oh.CM_PER_HARTREE),
                gradient_covariance_error=float(np.max(abs(q.gradient_hartree_per_bohr-t@p.gradient_hartree_per_bohr))),
                Hessian_covariance_error=float(np.max(abs(q.hessian_hartree_per_bohr2-t@p.hessian_hartree_per_bohr2@t.T)))))
    for arc in (-.5,-.15,-.05,.15,.5):
        packet=dict(np.load(owner.FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'));xyz=packet['xyz']
        f=next(f.base for f in model.base.fields if hasattr(f.base,'kernel')
               and np.max(abs(f.base.kernel.reference-xyz))<1e-9)
        _,j,h=f.kernel.value(xyz);n=j.shape[1];rigid=previous.eckart_rigid_constraint_rows(xyz,owner.MASS)
        a=np.linalg.solve(np.vstack((j.T,rigid)),np.vstack((np.eye(n),np.zeros((6,n)))))
        b=-np.einsum('ia,ajk,jb,kc->ibc',a,h.transpose(2,0,1),a,a,optimize=True)
        p=model(xyz);dg=p.gradient_hartree_per_bohr/oh.BOHR_TO_ANGSTROM-packet['gradient']
        dh=p.hessian_hartree_per_bohr2/oh.BOHR_TO_ANGSTROM**2-packet['hessian']
        derivatives.append(dict(arc=arc,gradient_residual=float(np.max(abs(a.T@dg))),
            Hessian_residual=float(np.max(abs(a.T@dh@a+np.einsum('i,iab->ab',dg,b))))))
    if (max(abs(p['energy_error_cm']) for p in checks)>1e-5
            or max(p['gradient_covariance_error'] for p in checks)>1e-8
            or max(p['Hessian_covariance_error'] for p in checks)>1e-7
            or max(max(p['gradient_residual'],p['Hessian_residual']) for p in derivatives)>1e-8):
        raise ValueError('rigid invariance or acquired intrinsic derivatives failed')
    (folder/'invariance.json').write_text(json.dumps(dict(case=case,rotated_translated_points=checks,
        protected_intrinsic_jets=derivatives,new_source_observations=0,rate_parameters_changed=False),indent=2)+'\n')
    old=oh.ROOT/'docs/reports/native_eckart_closure_20261026'/case/'original_PES_complete_rates.json'
    shutil.copy2(old,folder/old.name)
    comparison.CASE=case;comparison.MASS=owner.MASS;comparison.FOLDER=folder
    comparison.identity_extra_files=[Path(__file__).resolve(),Path(previous.__file__).resolve(),
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/eckart_invariant_field.py',
        oh.ROOT/'packages/matrix-smith/src/matrix_smith/eckart_alignment.py',
        oh.ROOT/'packages/matrix-smith/src/matrix_smith/curvilinear_tunneling.py',
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/irc_energy_completion.py']
    report=comparison.acquire_fields(model,raw)
    if report['failed']:raise RuntimeError('all original nodes required; no dropped fields')
    comparison.rates()


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
