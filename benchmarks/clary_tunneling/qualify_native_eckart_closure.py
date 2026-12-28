"""Fixed-data qualification of native fits in the vibrational Eckart gauge.

No source acquisition is repeated. Five cached Cartesian jets determine the
local fields; all fitted transverse derivatives are recomputed. This is a
candidate until both complete molecular rate comparisons are available.
"""
from pathlib import Path
import json,socket
import numpy as np
import fit_oh_ch4_local_native_partition as oh
import qualify_nh3_native_scalar_rates as nh
import qualify_oh_ch4_local_native_rates as comparison
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.irc_energy_completion import IRCEnergyCompletion
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows


def build(case):
    owner=oh if case=='OH_CH4' else nh
    base,raw=owner.prepare();fields=list(base.fields);geometry=[];audit=[]
    for i,field in enumerate(fields):
        if not isinstance(field,NativeLocalField):continue
        xyz=field.kernel.reference;geometry.append(xyz)
        if field.quartic_model is not None:continue
        arc=float(base.positions[i]);packet=dict(np.load(owner.FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'))
        rigid=eckart_rigid_constraint_rows(xyz,owner.MASS)
        fitted=NativeLocalField.from_cartesian_jet(field.atoms,field.kernel,xyz,
            packet['energy'],packet['gradient'],packet['hessian'],rigid_constraint_rows=rigid)
        _,j,h=field.kernel.value(xyz);n=j.shape[1]
        a=np.linalg.solve(np.vstack((j.T,rigid)),np.vstack((np.eye(n),np.zeros((6,n)))))
        b=-np.einsum('ia,ajk,jb,kc->ibc',a,h.transpose(2,0,1),a,a,optimize=True)
        p=fitted(xyz);dg=p.gradient_hartree_per_bohr/oh.BOHR_TO_ANGSTROM-packet['gradient']
        dh=p.hessian_hartree_per_bohr2/oh.BOHR_TO_ANGSTROM**2-packet['hessian']
        record=dict(arc=arc,internal_gradient_residual=float(np.max(abs(a.T@dg))),
            internal_Hessian_residual=float(np.max(abs(a.T@dh@a+np.einsum('i,iab->ab',dg,b)))))
        if max(record['internal_gradient_residual'],record['internal_Hessian_residual'])>1e-9:
            raise ValueError('intrinsic source jet not preserved')
        audit.append(record);fields[i]=fitted
    path=json.loads((oh.SOURCE/case/'path.json').read_text())
    refs=json.loads((oh.SOURCE/case/'references.json').read_text())
    rx=np.asarray(refs['reactant_embedded_xyz_A'])
    if case=='OH_CH4':
        px=np.asarray(json.loads((oh.OUT/'product_geometry_checkpoint.json').read_text())['xyz_angstrom'])
    else:
        px=np.asarray(json.loads((oh.SOURCE/case/'product_references.json').read_text())['product_embedding_xyz_A'])
    definition=next(f.kernel.definition for f in fields if isinstance(f,NativeLocalField))
    progress=oh.internal_progress(definition,path,[rx,*geometry,px],masses=owner.MASS,project_rigid=True)
    # Native endpoints unchanged; source path and protected centers unchanged.
    positions=base.positions.copy();positions[0]=progress.value(rx);positions[-1]=progress.value(px)
    partition=NativeFieldPartition(fields,positions,progress)
    e0=refs['reactant_energy_kcal']/oh.EH_KCAL
    s=[positions[0]];residual=[0.];source_count=0
    for row in sorted(path['points']+path['rejected_fields'],key=lambda r:r['arc_A_sqrt_amu']):
        xyz=np.asarray(row['xyz_A']);position=progress.value(xyz)
        if not positions[0]<position<positions[-1]:continue
        s.append(position);residual.append(e0+row['electronic_cm']/oh.CM_PER_HARTREE-partition(xyz).energy_hartree)
        source_count+=1
    s.append(positions[-1]);residual.append(0.)
    protected={float(x):4 if abs(x)<1e-12 else 2 for x in positions[1:-1]}
    return IRCEnergyCompletion(partition,progress,s,residual,protected_orders=protected),raw,audit,source_count


def run(case):
    owner=oh if case=='OH_CH4' else nh
    model,raw,audit,count=build(case)
    folder=oh.ROOT/'docs/reports/native_eckart_closure_20261026'/case;folder.mkdir(parents=True,exist_ok=True)
    (folder/'plan.json').write_text(json.dumps(dict(case=case,source_Hessians=5,
        source_IRC_energies=count,new_source_observations=0,rate_parameters_changed=False,
        intrinsic_jet_audit=audit,metric='rigid-projected Wilson geometry metric'),indent=2)+'\n')
    comparison.CASE=case;comparison.MASS=owner.MASS;comparison.FOLDER=folder
    comparison.identity_extra_files=[Path(__file__).resolve(),
        oh.ROOT/'packages/matrix-smith/src/matrix_smith/eckart_chart.py',
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/irc_energy_completion.py']
    report=comparison.acquire_fields(model,raw)
    if report['failed']:raise RuntimeError('inadmissible full molecular support; no dropped nodes')
    comparison.rates()


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
