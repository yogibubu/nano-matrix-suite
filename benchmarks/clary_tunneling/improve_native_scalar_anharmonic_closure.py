"""Fixed-budget stationary-donor completion, tested on both existing cases."""
from pathlib import Path
import json,socket
import numpy as np
import fit_oh_ch4_local_native_partition as oh
import qualify_nh3_native_scalar_rates as nh
import qualify_oh_ch4_local_native_rates as comparison
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.native_anharmonic_transport import complete_native_anchor,NativeFieldSum
from matrix_architect.native_transverse_completion import C4CartesianPath,TransverseNativeDisplacement
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_gf import acquire_tiered_anharmonic
from matrix_smith.eckart_chart import build_eckart_constrained_gic_chart


def run(case):
    owner=oh if case=='OH_CH4' else nh
    model,raw=owner.prepare();mass=owner.MASS
    folder=oh.ROOT/'docs/reports/native_scalar_transverse_completion_20261026'/case
    folder.mkdir(parents=True,exist_ok=True)
    data=json.loads((oh.SOURCE/case/'path.json').read_text())
    points=data['points']+data['rejected_fields']
    ordered=sorted(points,key=lambda p:p['arc_A_sqrt_amu'])
    curve=C4CartesianPath([p['arc_A_sqrt_amu'] for p in ordered],
        [p['xyz_A'] for p in ordered],
        [(np.asarray(p['tangent'])/np.repeat(np.sqrt(mass),3)).reshape(-1,3) for p in ordered])
    ts_index=int(np.argmin(abs(model.positions-model.progress.value(raw['xyz']))))
    ts=model.fields[ts_index];fields=[];audits=[]
    for i,field in enumerate(model.fields):
        if not isinstance(field,NativeLocalField) or i==ts_index:
            fields.append(field);continue
        xyz=field.kernel.reference
        source=min(points,key=lambda p:np.linalg.norm(np.asarray(p['xyz_A'])-xyz))
        if np.linalg.norm(np.asarray(source['xyz_A'])-xyz)>1e-6:raise ValueError('fixed acquired IRC center required')
        minimum=model.fields[0 if i<ts_index else -1]
        chart=build_eckart_constrained_gic_chart(field.kernel.definition,xyz,mass,tolerance=2e-12)
        completed,audit=complete_native_anchor(field,xyz,mass,np.asarray(source['tangent']),ts,minimum,
            rigid_constraint_rows=chart.rigid_constraint_rows)
        # Correct only transverse cubic/quartic terms. The fitted electronic
        # IRC and its harmonic block remain exactly unchanged at every node.
        skip=1 if case=='OH_CH4' else 0
        w=np.asarray(source['frequencies_cm'])[skip:]
        vectors=np.asarray(source['vectors'])[:,skip:]
        l=vectors/np.repeat(np.sqrt(mass),3)[:,None]*np.sqrt(oh.KANG/w)[None,:]
        point=oh.chart_map(field.kernel.definition,xyz,mass,l,folder/f'anchor_geometry_{source["arc_A_sqrt_amu"]:+.2f}')
        _,a,_=point(np.zeros(len(w)));_,j,_=field.kernel.value(xyz)
        transverse=TransverseNativeDisplacement(field.kernel,model.progress,curve,np.linalg.pinv((a.T@j).T))
        cache=folder/f'correction_{source["arc_A_sqrt_amu"]:+.2f}.npz'
        if cache.exists():
            saved=np.load(cache);quartic=NativeCoordinateQuartic(saved['quadratic'],saved['cubic'],saved['quartic'])
        else:
            packets={}
            def packet(q):
                key=tuple(q)
                if key not in packets:
                    x,a,b=point(q);p=completed(x);r=field(x)
                    g=(p.gradient_hartree_per_bohr-r.gradient_hartree_per_bohr)/oh.BOHR_TO_ANGSTROM
                    h=(p.hessian_hartree_per_bohr2-r.hessian_hartree_per_bohr2)/oh.BOHR_TO_ANGSTROM**2
                    packets[key]=(p.energy_hartree-r.energy_hartree,a.T@g,
                        a.T@h@a+np.einsum('i,iab->ab',g,b))
                return packets[key]
            scans=[acquire_tiered_anharmonic(lambda q:packet(q)[0],lambda q:packet(q)[1],lambda q:packet(q)[2],
                np.zeros(len(w)),reaction_mode=0,primary_modes=range(1,len(w)),steps=h) for h in (.04,.06)]
            c,q=[np.nan_to_num((.06**2*scans[0][k]-.04**2*scans[1][k])/(.06**2-.04**2)) for k in ('cubic','quartic')]
            quartic=NativeCoordinateQuartic.from_geometry_realization(np.zeros((len(w),len(w))),c,q,transverse,point)
            np.savez_compressed(cache,quadratic=quartic.quadratic,cubic=quartic.cubic,quartic=quartic.quartic)
        correction=NativeLocalField(field.atoms,transverse,0.,np.zeros(len(w)),np.zeros((len(w),len(w))),quartic)
        audit['arc']=source['arc_A_sqrt_amu'];audits.append(audit)
        fields.append(NativeFieldSum([field,correction],[1.,1.]))
    fitted=NativeFieldPartition(fields,model.positions,model.progress)
    manifest=json.loads((oh.BASE/case/'owner_aligned_fields/fields.json').read_text())
    invariance=[]
    for item in manifest['nodes']:
        xyz=np.load(oh.ROOT/item['file'])['xyz'];old=model(xyz);new=fitted(xyz)
        invariance.append(dict(arc=item['arc_A_sqrt_amu'],energy_error_cm=(new.energy_hartree-old.energy_hartree)*oh.CM_PER_HARTREE,
            gradient_error=float(np.max(abs(new.gradient_hartree_per_bohr-old.gradient_hartree_per_bohr))),
            Hessian_error=float(np.max(abs(new.hessian_hartree_per_bohr2-old.hessian_hartree_per_bohr2)))))
    (folder/'IRC_invariance.json').write_text(json.dumps(invariance,indent=2)+'\n')
    if any(abs(r['energy_error_cm'])>1e-5 or r['gradient_error']>1e-7 or r['Hessian_error']>1e-6 for r in invariance):
        raise ValueError('transverse completion changed the fixed IRC E/G/H')
    (folder/'completion_plan.json').write_text(json.dumps(dict(case=case,anchors=audits,
        donor_rule='minimum/TS scalar fields; convex weight from the acquired mass-whitened transverse Hessian',
        exact_IRC_E_G_H=True,local_gauge='frozen Eckart',pure_transverse_cubic_quartic_correction=True,
        exact_TS_fourjet=True,additional_source_points=0,
        rate_parameters_changed=False),indent=2)+'\n')
    comparison.CASE=case;comparison.MASS=mass;comparison.FOLDER=folder
    comparison.identity_extra_files=[Path(__file__).resolve(),oh.ROOT/'packages/matrix-architect/src/matrix_architect/native_anharmonic_transport.py',
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/native_transverse_completion.py']
    report=comparison.acquire_fields(fitted,raw)
    if report['failed']:
        print('STATIONARY_COMPLETION_REJECTED',case,report['failed'],flush=True)
        return
    comparison.rates()


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
