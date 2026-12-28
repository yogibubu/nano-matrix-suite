"""Freeze intrinsic TS cubic/quartic coefficients in the chemical native basis.

Intermediate quadratic fields receive the missing pure transverse terms.
Existing minimum fields supply the endpoint quartics. No displaced TS Taylor
expansion is evaluated on the IRC, and no source point is acquired.
"""
from pathlib import Path
import json,socket
import numpy as np
import fit_oh_ch4_local_native_partition as oh
import qualify_nh3_native_scalar_rates as nh
import qualify_oh_ch4_local_native_rates as comparison
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.native_anharmonic_transport import NativeFieldSum
from matrix_architect.native_transverse_completion import C4CartesianPath,TransverseNativeDisplacement


def build(case):
    owner=oh if case=='OH_CH4' else nh;model,raw=owner.prepare();mass=owner.MASS
    source=json.loads((oh.SOURCE/case/'path.json').read_text())
    points=sorted(source['points']+source['rejected_fields'],key=lambda p:p['arc_A_sqrt_amu'])
    curve=C4CartesianPath([p['arc_A_sqrt_amu'] for p in points],[p['xyz_A'] for p in points],
        [(np.asarray(p['tangent'])/np.repeat(np.sqrt(mass),3)).reshape(-1,3) for p in points])
    ts_index=int(np.argmin(abs(model.positions-model.progress.value(raw['xyz']))));ts=model.fields[ts_index]
    n=len(ts.linear);kernel=TransverseNativeDisplacement(ts.kernel,model.progress,curve,np.eye(n))
    polynomial=NativeCoordinateQuartic(np.zeros((n,n)),ts.quartic_model.cubic,ts.quartic_model.quartic)
    correction=NativeLocalField(ts.atoms,kernel,0.,np.zeros(n),np.zeros((n,n)),polynomial)
    fields=[NativeFieldSum([f,correction],[1.,1.]) if isinstance(f,NativeLocalField) and i!=ts_index else f
            for i,f in enumerate(model.fields)]
    fitted=NativeFieldPartition(fields,model.positions,model.progress)
    return fitted,model,raw,mass


def run(case):
    fitted,original,raw,mass=build(case)
    folder=oh.ROOT/'docs/reports/native_scalar_intrinsic_completion_20261026'/case
    folder.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((oh.BASE/case/'owner_aligned_fields/fields.json').read_text());checks=[]
    for item in manifest['nodes']:
        xyz=np.load(oh.ROOT/item['file'])['xyz'];a=original(xyz);b=fitted(xyz)
        checks.append(dict(arc=item['arc_A_sqrt_amu'],energy_error_cm=(b.energy_hartree-a.energy_hartree)*oh.CM_PER_HARTREE,
            gradient_error=float(np.max(abs(b.gradient_hartree_per_bohr-a.gradient_hartree_per_bohr))),
            Hessian_error=float(np.max(abs(b.hessian_hartree_per_bohr2-a.hessian_hartree_per_bohr2)))))
    (folder/'plan.json').write_text(json.dumps(dict(case=case,new_source_points=0,rate_parameters_changed=False,
        closure='unchanged TS intrinsic native cubic/quartic coefficients, purely transverse completion of intermediate fields',
        exact_TS_fourjet=True,IRC_invariance=checks),indent=2)+'\n')
    if any(abs(c['energy_error_cm'])>1e-5 or c['gradient_error']>1e-7 or c['Hessian_error']>1e-6 for c in checks):
        raise ValueError('IRC E/G/H invariance failed')
    comparison.CASE=case;comparison.MASS=mass;comparison.FOLDER=folder
    comparison.identity_extra_files=[Path(__file__).resolve(),oh.ROOT/'packages/matrix-architect/src/matrix_architect/native_transverse_completion.py']
    report=comparison.acquire_fields(fitted,raw)
    if report['failed']:
        print('INTRINSIC_COMPLETION_REJECTED',case,report['failed'],flush=True);return
    comparison.rates()


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
