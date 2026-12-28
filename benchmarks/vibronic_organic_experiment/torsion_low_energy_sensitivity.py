"""Direct low-energy DVR sensitivity to the uncertain high-energy region.

This is a diagnostic of an unqualified global fit, not a replacement for its
failed validation gates. Existing curvilinear sine DVR retains the exact
rigid-rotor inverse mass metric, its mixed terms and the volume connection.
No external control values are used to fit or correct a potential.
"""
from pathlib import Path
import argparse,hashlib,json,socket,time
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair,PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('frozen','proposal','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    f=json.loads(a.frozen.read_text());plan=json.loads(a.proposal.read_text());blocks=_read_fchk_blocks(Path(f['observations'][0]['path']));r=np.asarray(blocks['Current cartesian coordinates']).reshape(-1,3);m=np.asarray(blocks['Real atomic weights'])*1822.888486209
    chart=RigidRotorMetric(r,m,tuple(tuple(v-1 for v in pair) for pair in plan['central_bonds']),tuple(tuple(v) for v in plan['rotating_atom_indices_zero_based']))
    result=dict(host=socket.getfqdn(),new_electronic_jobs=0,global_fit_still_unqualified=True,purpose='Determine relevance of high-energy interpolation errors to low bound torsional levels; not a full spectrum qualification',source_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),kinetic='Exact rigid-rotor Cartesian metric, Schur rotation reduction and full physical volume connection',cases=[])
    for index in (48,49,50):
        c=f['candidates'][index];surface=PeriodicGapResidualSurface(LocalAdiabaticPair.from_dict(c['gap_model']),c['reference_gap'],PeriodicHermiteKernelField.from_dict(c['residual_reference']),PeriodicHermiteKernelField.from_dict(c['residual_correction']))
        for count in (31,41):
            bound=np.deg2rad(75.);bounds=[[-bound,bound]]*2;quadrature=2*count+1
            cache={}
            def fields(q):
                key=(q.shape,q.tobytes())
                if key not in cache:cache[key]=chart.fields(q)
                return cache[key]
            started=time.monotonic();operator=CurvilinearSineDVR(bounds,[count,count],[quadrature,quadrature],lambda q:fields(q)[0],lambda q:fields(q)[1],lambda q:surface.evaluate(q)[0])
            solved=operator.solve(levels=24,tolerance=1e-10);waves=operator.quadrature_wavefunctions(solved['eigenvectors']);density=abs(waves)**2;v=operator.potential.ravel();points=operator.points
            high=v>=2000.;wall=np.any(abs(points)>np.deg2rad(65.),axis=1)
            row=dict(candidate=index,basis_per_axis=count,quadrature_per_axis=quadrature,wall_degree=75.,energies_cm=solved['energies_cm'].tolist(),transition_energies_cm=(solved['energies_cm']-solved['energies_cm'][0]).tolist(),maximum_residual_cm=float(solved['residuals_cm'].max()),probability_above_2000_cm=(density[high].sum(axis=0)).tolist(),probability_outer_10_degrees=density[wall].sum(axis=0).tolist(),elapsed_seconds=time.monotonic()-started)
            if index==48 and count==41:
                shifted=[];switch=np.clip((v-1500.)/1000.,0,1);switch=switch**2*(3-2*switch)
                for sign in (-1,1):
                    changed=CurvilinearSineDVR(bounds,[count,count],[quadrature,quadrature],lambda q:fields(q)[0],lambda q:fields(q)[1],v+sign*500*switch)
                    levels=changed.solve(levels=24,tolerance=1e-10)['energies_cm'];shifted.append(dict(high_region_change_cm=sign*500,level_changes_cm=(levels-solved['energies_cm']).tolist()))
                row['high_energy_tail_sensitivity']=shifted
            result['cases'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print('case',index,count,'E0',row['energies_cm'][0],'Emax',row['energies_cm'][-1],'tailmax',max(row['probability_above_2000_cm']),'wallmax',max(row['probability_outer_10_degrees']),flush=True)
    result['status']='completed-low-energy-diagnostic';a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
