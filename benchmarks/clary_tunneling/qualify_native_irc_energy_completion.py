"""Use existing IRC energies and re-evaluate the resident scalar Hamiltonian.

Source acquisitions are unchanged. All transverse derivatives are recomputed
from the completed scalar potential, including its progress derivatives.
"""
from pathlib import Path
import json,socket
import numpy as np
import fit_oh_ch4_local_native_partition as oh
import qualify_nh3_native_scalar_rates as nh
import qualify_oh_ch4_local_native_rates as comparison
from matrix_architect.irc_energy_completion import IRCEnergyCompletion


def build(case):
    owner=oh if case=='OH_CH4' else nh;base,raw=owner.prepare()
    source=json.loads((oh.SOURCE/case/'path.json').read_text());references=json.loads((oh.SOURCE/case/'references.json').read_text())
    points=sorted(source['points']+source['rejected_fields'],key=lambda r:r['arc_A_sqrt_amu'])
    e0=references['reactant_energy_kcal']/oh.EH_KCAL
    s=[base.positions[0]];delta=[0.]
    retained=[]
    for point in points:
        xyz=np.asarray(point['xyz_A']);position=base.progress.value(xyz)
        if not s[0]<position<base.positions[-1]:continue
        retained.append(point);s.append(position)
        delta.append(e0+point['electronic_cm']/oh.CM_PER_HARTREE-base(xyz).energy_hartree)
    s.append(base.positions[-1]);delta.append(0.)
    protected={float(x):4 if abs(x)<1e-12 else 2 for x in base.positions[1:-1]}
    model=IRCEnergyCompletion(base,base.progress,s,delta,protected_orders=protected)
    return model,base,raw,owner,retained,e0


def run(case):
    model,base,raw,owner,points,e0=build(case)
    folder=oh.ROOT/'docs/reports/native_scalar_IRC_energy_completion_20261026'/case
    folder.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((owner.FOLDER/'path_fields/fields.json').read_text())
    audit=[]
    for item in manifest['nodes']:
        original=dict(np.load(oh.ROOT/item['file']));arc=float(original['arc']);xyz=original['xyz']
        p=model(xyz);r=base(xyz)
        point=min(points,key=lambda row:abs(row['arc_A_sqrt_amu']-arc))
        if abs(point['arc_A_sqrt_amu']-arc)>1e-9:raise ValueError('existing IRC energy required')
        target=point['electronic_cm'];error=(p.energy_hartree-e0)*oh.CM_PER_HARTREE-target
        if abs(error)>1e-5:raise ValueError('IRC electronic energy interpolation failed')
        audit.append(dict(arc=arc,electronic_energy_error_cm=float(error),
            gradient_change=float(np.max(abs(p.gradient_hartree_per_bohr-r.gradient_hartree_per_bohr))),
            Hessian_change=float(np.max(abs(p.hessian_hartree_per_bohr2-r.hessian_hartree_per_bohr2)))))
    (folder/'plan.json').write_text(json.dumps(dict(case=case,source_electronic_energies=len(points),
        source_Hessians=5,additional_source_points=0,rate_parameters_changed=False,
        protected_orders=model.protected_orders,IRC_audit=audit),indent=2)+'\n')
    for row in audit:
        if any(abs(row['arc']-a)<1e-9 for a in (-.5,-.15,-.05,0.,.15,.5)):
            if row['gradient_change']>1e-7 or row['Hessian_change']>1e-6:
                raise ValueError('acquired E/G/H constraint changed')
    comparison.CASE=case;comparison.MASS=owner.MASS;comparison.FOLDER=folder
    comparison.identity_extra_files=[Path(__file__).resolve(),oh.ROOT/'packages/matrix-architect/src/matrix_architect/irc_energy_completion.py']
    report=comparison.acquire_fields(model,raw)
    if report['failed']:
        print('IRC_ENERGY_COMPLETION_REJECTED',case,report['failed'],flush=True);return
    comparison.rates()


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
