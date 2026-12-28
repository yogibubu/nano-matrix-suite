"""Finite-temperature diagnostic of the low-energy torsional domain.

Assemble the existing curvilinear weak-form operator by BLAS contractions,
not a new kinetic approximation. This diagnostic does not requalify a
failed global potential or compute a molecular fluorescence spectrum.
"""
from pathlib import Path
import argparse,hashlib,json,socket,time
import numpy as np
from scipy.linalg import eigh
from scipy.fft import dstn
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair,PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('frozen','proposal','output'):p.add_argument(key,type=Path)
    p.add_argument('--wall-degree',type=float,default=75.);p.add_argument('--tail-change-cm',type=float,default=0.);p.add_argument('--basis-counts',type=int,nargs='+',default=[31,41,51]);p.add_argument('--candidate-index',type=int,default=48);p.add_argument('--save-eigenvectors',action='store_true');a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    f=json.loads(a.frozen.read_text());plan=json.loads(a.proposal.read_text());c=f['candidates'][a.candidate_index];b=_read_fchk_blocks(Path(f['observations'][0]['path']));chart=RigidRotorMetric(np.asarray(b['Current cartesian coordinates']).reshape(-1,3),np.asarray(b['Real atomic weights'])*1822.888486209,tuple(tuple(v-1 for v in pair) for pair in plan['central_bonds']),tuple(tuple(v) for v in plan['rotating_atom_indices_zero_based']))
    surface=PeriodicGapResidualSurface(LocalAdiabaticPair.from_dict(c['gap_model']),c['reference_gap'],PeriodicHermiteKernelField.from_dict(c['residual_reference']),PeriodicHermiteKernelField.from_dict(c['residual_correction']));temperature=298.15;kt=.6950348004861274*temperature
    result=dict(host=socket.getfqdn(),new_electronic_jobs=0,global_fit_still_unqualified=True,molecular_spectrum_computed=False,temperature_K=temperature,tail_change_cm=a.tail_change_cm,wall_degree=a.wall_degree,source_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),candidate_index=a.candidate_index,cases=[])
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if old['source_sha256']!=result['source_sha256'] or old.get('candidate_index',48)!=a.candidate_index or old.get('tail_change_cm',0.)!=a.tail_change_cm or old.get('wall_degree',75.)!=a.wall_degree:raise ValueError('Resume must retain the identical source model')
        result=old
    for count in a.basis_counts:
        if any(c['basis_per_axis']==count for c in result['cases']):continue
        started=time.monotonic();bound=np.deg2rad(a.wall_degree);cache={}
        def fields(q):
            if 'fields' not in cache:cache['fields']=chart.fields(q)
            return cache['fields']
        def potential(q):
            v=surface.evaluate(q)[0];u=np.clip((v-1500.)/1000.,0,1);return v+a.tail_change_cm*u*u*(3-2*u)
        op=CurvilinearSineDVR([[-bound,bound]]*2,[count,count],[2*count+1]*2,lambda q:fields(q)[0],lambda q:fields(q)[1],potential);size=count*count;unit=np.eye(size).reshape(count,count,size)
        A=op._transform(unit).reshape(-1,size);D=[op._transform(unit,j).reshape(-1,size)-op.connection[...,j].reshape(-1,1)*A for j in range(2)];potential=op.potential.ravel();metric=op.metric.reshape(-1,2,2)
        H=A.T@(potential[:,None]*A)
        for i in range(2):
            flux=sum(metric[:,i,j,None]*D[j] for j in range(2));H+=.5*(D[i].T@flux)
        H=(H+H.T)/2
        random=np.random.default_rng(411).normal(size=size);nodal=dstn(random.reshape(count,count),type=1,norm='ortho').ravel();expected=dstn((H@random).reshape(count,count),type=1,norm='ortho').ravel();action_error=float(abs(op@nodal-expected).max())
        def thermal(matrix,checkpoint=None):
            e,vec=eigh(matrix,check_finite=False,driver='evd')
            if checkpoint is not None:np.savez(checkpoint,energies_cm=e,sine_coefficients=vec,basis_count=count,quadrature_count=2*count+1,bounds=np.array([[-bound,bound]]*2),candidate_index=a.candidate_index,source_sha256=result['source_sha256'])
            raw=np.exp(-(e-e[0])/kt);Z=float(raw.sum());weight=raw/Z;retained=int(np.searchsorted(np.cumsum(weight),1-1e-11)+1);wave=A@vec[:,:retained];density=(wave*wave)@weight[:retained];q=op.points
            return dict(ground_energy_cm=float(e[0]),relative_partition=Z,free_energy_cm=float(e[0]-kt*np.log(Z)),states_in_density=retained,discarded_density_weight=float(weight[retained:].sum()),probability_above_2000_cm=float(density[potential>=2000].sum()),probability_outer_10_degrees=float(density[np.any(abs(q)>np.deg2rad(a.wall_degree-10.),axis=1)].sum()),mean_q_degree=np.rad2deg(density@q).tolist(),mean_cos_2q=(density@np.cos(2*q)).tolist(),density_normalization=float(density.sum()))
        row=dict(basis_per_axis=count,quadrature_per_axis=2*count+1,dense_action_difference_cm=action_error,thermal=thermal(H,a.output.with_name(a.output.stem+f'-basis{count}.npz') if a.save_eigenvectors else None))
        if count==41 and a.tail_change_cm==0:
            switch=np.clip((potential-1500.)/1000.,0,1);switch=switch**2*(3-2*switch);delta=A.T@((500*switch)[:,None]*A);row['tail_changes']=[dict(high_region_change_cm=sign*500,thermal=thermal(H+sign*delta)) for sign in (-1,1)]
        row['elapsed_seconds']=time.monotonic()-started;result['cases'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print(row,flush=True)
        # Release the large arrays while keeping callback closure cells bound.
        A=op=None
        del D,H,unit
    result['status']='completed-finite-temperature-domain-diagnostic';a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
