"""A priori inverse-fourth coverage over the whole stored reactive channel.

Exactly five off-TS Hessians are selected by geometry, before any field/rate
comparison. All packets already exist. The same scalar and conditional-jet
owners are reused. Original checkpoint directories are never overwritten.
"""
import json,socket,shutil
import numpy as np
import qualify_local_native_transfer as workflow
import prepare_ethane_native_transfer as prep
import qualify_ethane_local_torsion as local
import qualify_adiabatic_lam_sam_oracle as portability
from matrix_architect.reactive_bond_order import ReactiveBondOrderFunctions

ROOT=prep.ROOT;OUT=ROOT/'docs/reports/five_hessian_full_channel_20261027'

def run():
    if socket.gethostname()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
    folder=OUT/'H_C2H6';folder.mkdir(parents=True,exist_ok=True)
    old=prep.FOLDER;data=json.loads((prep.DATA/'reference_preparation.json').read_text());xyz=np.array(data['TS_xyz_A'])
    rows=sorted(local.rows(),key=lambda r:r['arc_A_sqrt_amu'])
    definition=__import__('extend_polyatomic_campaign').chemical_chart();pairs=[tuple(i-1 for i in p.atoms)for p in definition.primitives if p.function=='R']
    rx=np.array(data['reactant_embedded_xyz_A']);last=np.array(rows[-1]['xyz_A'])
    ratios=np.array([np.linalg.norm(last[i]-last[j])/np.linalg.norm(rx[i]-rx[j])for i,j in pairs])
    breaking=pairs[int(np.argmax(ratios))];forming=pairs[int(np.argmin(ratios))]
    lengths=[np.linalg.norm(xyz[i]-xyz[j])for i,j in (breaking,forming)]
    progress=ReactiveBondOrderFunctions(len(prep.MASS),breaking,forming,lengths,(4.,4.))
    u0=progress.progress(xyz).value
    def u(r):return progress.progress(np.array(r['xyz_A'])).value-u0
    from matrix_architect.reaction_path_hessian_fit import select_five_hessian_centers
    indices=select_five_hessian_centers([r['arc_A_sqrt_amu']for r in rows],[u(r)for r in rows])
    arcs=[float(rows[i]['arc_A_sqrt_amu'])for i in indices]
    packets={}
    for arc in arcs:
        paths=[old/f'cartesian_anchor_{arc:+.2f}.npz',local.OUT/f'cartesian_{arc:+.2f}.npz']
        packets[arc]=next((p for p in paths if p.exists()),None)
        if packets[arc] is None:raise ValueError('existing Cartesian Hessian missing at '+str(arc))
    plan=dict(schema='matrix.five_hessian_channel_coverage.v1',selection='three reactant and two product targets equally spaced in bounded inverse-fourth exchange progress; nearest unused existing geometry; arc tie break',anchor_arcs=arcs,source_Hessians=5,TS_Hessian=1,new_source_observations=0,reference_rates_used_in_selection=False,acceptance_relative_rate=.30)
    planfile=folder/'coverage_plan.json'
    if planfile.exists() and json.loads(planfile.read_text())!=plan:raise ValueError('frozen geometric plan changed')
    planfile.write_text(json.dumps(plan,indent=2)+'\n');print('FROZEN_GEOMETRY_PLAN',plan,flush=True)
    # Reuse source-bound stationary acquisitions, not the old off-TS Hessians.
    native=folder/'native_sources';native.mkdir(exist_ok=True)
    for p in old.glob('*'):
        if p.is_file() and not p.name.startswith('cartesian_anchor_') and p.suffix in ('.npz','.xyzin','.xyz','.json'):
            target=native/p.name
            if not target.exists():shutil.copy2(p,target)
    original=prep.acquire;prep.FOLDER=native
    prep.acquire=lambda:original(anchor_positions=arcs,acquired_packets=packets)
    original_build=workflow.response.build
    def build(*a,**kw):
        kw.update(calibration_positions=arcs)
        return original_build(*a,**kw)
    workflow.response.build=build;workflow.OUT=OUT;workflow.EXTEND=True
    workflow.kinetic.frozen_measure=portability.portable_frozen_measure
    workflow.ethane()
if __name__=='__main__':run()
