"""Reference audit and matched counterterms for the normal-bundle partition."""
from pathlib import Path
import hashlib,importlib.util,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_variational'));sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.periodic_fields import PeriodicQuadraticBath
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
from matrix_trinity.adiabatic_rotation_partition import adiabatic_rotation_partition,retained_alpha_tensor
from matrix_trinity.saddle_rovibrational import modal_alpha_constants
from matrix_trinity.rectilinear_rovibrational import rectilinear_alpha_constants
from matrix_trinity.sonic_rovibrational import _ROTATIONAL_METRIC_CM
from matrix_rovib.vibin import modes_from_hessian
from matrix_rovib.isotopic_cubic import rovibrational_kinematics_from_modes
from matrix_gf.harmonic import CM_PER_HARTREE


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical audit only')
    # Separate immutable snapshot: running grid workers keep their original
    # owner file and request hash. The extension below adds reference jets.
    path=ROOT/'normal_reference_owner.py';spec=importlib.util.spec_from_file_location('normal_reference_owner',path)
    normal=importlib.util.module_from_spec(spec);spec.loader.exec_module(normal)
    root=ROOT/'cartesian_normal_bath';out=root/'predictive_hermite';z=np.load(root/'source.npz')
    angular=ROOT/'global_angular_chart';chart=RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()))
    model=PeriodicQuadraticBath.from_dict(json.loads((out/'model.json').read_text()));surface=DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()))
    old=chart.cartesian_jet(np.zeros(4));v=model.evaluate(np.zeros((1,4)),second=True)
    values={k:value[0] for k,value in v.items() if isinstance(value,np.ndarray)}
    jet=normal.cartesian_mean_reference_jet(old['geometry_A'],old['tangent'][:,:4].reshape(9,3,4),old['second'][:,:4,:4].reshape(9,3,4,4),z['frame'][0],z['frame_first'][0],values)
    mass=z['masses_amu'];source=np.load(ROOT/'analytic_4D/native_source.npz')
    canonical=mass_eckart_cartesian_jet(jet['geometry'],source['reference_A'],mass,jet['first'],jet['second'])
    x=canonical['coordinates_angstrom'];D=canonical['tangents'];DD=canonical['second_derivatives']
    Hb=values['hessian'];dg=values['force_first'];Ha=surface.baseline.reference_hessian-dg.T@np.linalg.solve(Hb,dg)
    partition=adiabatic_rotation_partition(x,mass,D,DD,Ha,np.zeros((4,4,4)),Hb)
    parent=np.load(ROOT/'parent_cartesian_field.npz');xyz=parent['coordinates_angstrom'];F2=parent['F2']
    w,modes=modes_from_hessian(mass,F2[np.tril_indices(27)],xyz);cart=modes.reshape(21,27).T/np.sqrt(np.repeat(mass,3))[:,None]
    cubic=np.einsum('ijk,ia,jb,kc->abc',parent['F3'],cart,cart,cart,optimize=True)
    full=rectilinear_alpha_constants(xyz,mass,modes,w,cubic);scales=np.sqrt(_ROTATIONAL_METRIC_CM/abs(w))
    fulltensor=modal_alpha_constants(w,cubic*CM_PER_HARTREE*np.einsum('i,j,k->ijk',scales,scales,scales),np.zeros((21,21,21)),full.metric_zero_cm,full.metric_first_cm,full.metric_second_diagonal_cm)
    omitted_full=tuple(np.flatnonzero(w<0));full_ret=retained_alpha_tensor(fulltensor,omitted_full)
    kin=rovibrational_kinematics_from_modes(xyz,mass,modes);common=x-np.average(x,axis=0,weights=mass);target=kin.coordinates_principal_A-np.average(kin.coordinates_principal_A,axis=0,weights=mass)
    u,_,vt=np.linalg.svd((common*mass[:,None]).T@target);sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt);R=u@sign@vt;full_ret=R@full_ret@R.T
    reduced=partition.pop('reduced');paired=partition.pop('paired')
    omit_reduced=tuple(np.flatnonzero(reduced['frequencies_cm']<0));omit_paired=tuple(np.flatnonzero(paired['frequencies_cm']<0))
    reduced_ret=retained_alpha_tensor(reduced,omit_reduced);pair_ret=retained_alpha_tensor(paired,omit_paired)
    H=np.zeros((21,21));H[:4,:4]=Ha;H[4:,4:]=Hb
    metric=cartesian_internal_rotation_metric(x,mass,D,DD);L=np.linalg.cholesky(metric['kinetic_cm'][:21,:21]);e=np.linalg.eigvalsh(L.T@H@L)
    transformed=np.sign(e)*np.sqrt(abs(e));frequency_error=float(abs(transformed-w).max())
    arrays={k:value for k,value in partition.items() if isinstance(value,np.ndarray)}
    arrays.update(full_retained_tensor_MHz=full_ret,reduced_retained_tensor_MHz=reduced_ret,paired_retained_tensor_MHz=pair_ret,
        remainder_tensor_MHz=full_ret-reduced_ret-pair_ret,reference_D=D,reference_DD=DD,reference_geometry_A=x,
        transformed_frequencies_cm=transformed,full_frequencies_cm=w)
    np.savez_compressed(out/'partition.npz',**arrays)
    report=dict(schema='matrix.benchmark.normal_adiabatic_partition.v1',new_QM=0,full_modes=21,field_modes_removed=False,
        parent_field_sha256=hashlib.sha256((ROOT/'parent_cartesian_field.npz').read_bytes()).hexdigest(),
        full_F4_preserved_shape=list(parent['F4'].shape),maximum_full_harmonic_frequency_error_cm=frequency_error,
        omitted_full_observable_rows=list(map(int,omitted_full)),omitted_reduced_observable_rows=list(map(int,omit_reduced)),omitted_paired_observable_rows=list(map(int,omit_paired)),
        full_retained_tensor_MHz=full_ret.tolist(),reduced_retained_tensor_MHz=reduced_ret.tolist(),paired_retained_tensor_MHz=pair_ret.tolist(),
        remainder_tensor_MHz=(full_ret-reduced_ret-pair_ret).tolist(),scope=partition['scope'],final_DeltaVib_ready=False)
    (out/'partition_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if frequency_error>.01:raise ValueError('Normal-bundle reference does not conserve the full harmonic field')


if __name__=='__main__':main()
