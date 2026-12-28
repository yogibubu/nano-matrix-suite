"""Reference audit and matched counterterms for the normal-bundle partition."""
from pathlib import Path
import hashlib,json,os,sys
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
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
from matrix_trinity.coupled_bath_galerkin import rotational_metric_linear_completion
from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
from matrix_trinity.adiabatic_rotation_partition import adiabatic_rotation_partition,retained_alpha_tensor


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical audit only')
    root=ROOT/'eckart_physical_mean_bath';angular=ROOT/'global_angular_chart';label=os.environ.get('IA_ODD_ISOTOPE','parent');out=root/'partitions'/label;out.mkdir(parents=True,exist_ok=True)
    chart=RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()))
    model=PeriodicQuadraticBath.from_dict(json.loads((root/'d4_l0.4_r1e-06.json').read_text()))
    DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()))
    metadata=json.loads((root/'coordinates.json').read_text());v=model.evaluate(np.zeros((1,4)),second=True)
    conditional=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]);conditional['bath_order']=metadata['bath_order']
    raw=mean_tree_bath_jets(chart.path,np.zeros((1,4)),v['response'],v['response_first'],conditional,response_second=v['response_second'])
    source=np.load(ROOT/'analytic_4D/native_source.npz');mass=np.array(json.loads((ROOT/'isotopologues.json').read_text())['mass_sets'][label])
    canonical=mass_eckart_cartesian_jet(raw['geometry_A'][0],source['reference_A'],mass,raw['first'][0].reshape(9,3,21),raw['second'][0].reshape(9,3,21,21))
    x=canonical['coordinates_angstrom'];D=canonical['tangents'];DD=canonical['second_derivatives']
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    minimum=periodic_surface_from_dict(json.loads((ROOT/'physical_mean_bath/final_source_minimum_eckart/positive_w0.005_r1e-06_soft1.0.json').read_text()))
    v['hessian'][0];v['force_first'][0];Ha4=minimum.baseline.reference_hessian
    Ha=np.zeros((6,6));Ha[:4,:4]=Ha4;Ha[4:,4:]=conditional['explicit_hessian'][0];Hb=conditional['fast_hessian'][0]
    active=cartesian_internal_rotation_metric(x,mass,D[:,:,:6],DD[:,:,:6,:6])
    R2=eckart_rotational_metric_second(x,mass,D[:,:,:6],DD[:,:,:6,:6])['rotational_second_cm']
    vertex=active['kinetic_first_cm'][:6,6:,4:6].transpose(0,2,1)
    completed=rotational_metric_linear_completion(active['kinetic_cm'][None,:6,:6],vertex[None])[0]
    R2[:,:,4:6,4:6]=completed.transpose(2,3,0,1)
    partition=adiabatic_rotation_partition(x,mass,D,DD,Ha,np.zeros((6,6,6)),Hb,active_rotational_second_cm=R2)
    # The whole common native field is contracted for each isotope; its
    # geometry/mass metric is rebuilt rather than selecting molecular modes.
    reference=np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz');path=chart.path;order=np.array(metadata['bath_order']);ids=np.r_[np.arange(4),4+np.array([np.flatnonzero(path.bath_indices==k)[0] for k in order])]
    raw_base=path.cartesian_jet(np.zeros(4));base_jet=mass_eckart_cartesian_jet(raw_base['geometry_A'],source['reference_A'],mass,raw_base['tangent'][:,ids].reshape(9,3,21),raw_base['second'][:,ids[:,None],ids[None,:]].reshape(9,3,21,21))
    native_metric=cartesian_internal_rotation_metric(base_jet['coordinates_angstrom'],mass,base_jet['tangents'],base_jet['second_derivatives'])
    Rfull=eckart_rotational_metric_second(base_jet['coordinates_angstrom'],mass,base_jet['tangents'],base_jet['second_derivatives'])['rotational_second_cm']
    from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
    fulltensor=alpha_from_coordinate_metric(reference['reference_H_full'],reference['reference_C_full'],native_metric['kinetic_cm'],native_metric['kinetic_first_cm'],Rfull)
    w=fulltensor['frequencies_cm'];omitted_full=tuple(np.flatnonzero(w<0));full_ret=retained_alpha_tensor(fulltensor,omitted_full)
    parent=np.load(ROOT/'parent_cartesian_field.npz')
    reduced=partition.pop('reduced');paired=partition.pop('paired')
    omit_reduced=tuple(np.flatnonzero(reduced['frequencies_cm']<0));omit_paired=tuple(np.flatnonzero(paired['frequencies_cm']<0))
    reduced_ret=retained_alpha_tensor(reduced,omit_reduced);pair_ret=retained_alpha_tensor(paired,omit_paired)
    H=np.zeros((21,21));H[:6,:6]=Ha;H[6:,6:]=Hb
    metric=cartesian_internal_rotation_metric(x,mass,D,DD);L=np.linalg.cholesky(metric['kinetic_cm'][:21,:21]);e=np.linalg.eigvalsh(L.T@H@L)
    transformed=np.sign(e)*np.sqrt(abs(e));frequency_error=float(abs(transformed-w).max())
    arrays={k:value for k,value in partition.items() if isinstance(value,np.ndarray)}
    arrays.update(full_retained_tensor_MHz=full_ret,reduced_retained_tensor_MHz=reduced_ret,paired_retained_tensor_MHz=pair_ret,
        remainder_tensor_MHz=full_ret-reduced_ret-pair_ret,reference_D=D,reference_DD=DD,reference_geometry_A=x,
        transformed_frequencies_cm=transformed,full_frequencies_cm=w)
    np.savez_compressed(out/'partition.npz',**arrays)
    report=dict(schema='matrix.benchmark.physical_mean_six_coordinate_partition.v1',isotopologue=label,masses_amu=mass.tolist(),new_QM=0,full_modes=21,field_modes_removed=False,
        parent_field_sha256=hashlib.sha256((ROOT/'parent_cartesian_field.npz').read_bytes()).hexdigest(),
        full_F4_preserved_shape=list(parent['F4'].shape),maximum_full_harmonic_frequency_error_cm=frequency_error,
        omitted_full_observable_rows=list(map(int,omitted_full)),omitted_reduced_observable_rows=list(map(int,omit_reduced)),omitted_paired_observable_rows=list(map(int,omit_paired)),
        full_retained_tensor_MHz=full_ret.tolist(),reduced_retained_tensor_MHz=reduced_ret.tolist(),paired_retained_tensor_MHz=pair_ret.tolist(),
        remainder_tensor_MHz=(full_ret-reduced_ret-pair_ret).tolist(),scope='Six explicit odd coordinates with frozen-in-oscillator vibrational metric, exact physical mean tree, positive linear rotational completion and matched fifteen-mode paired fast bath',final_DeltaVib_ready=False)
    (out/'partition_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if frequency_error>.01:raise ValueError('Normal-bundle reference does not conserve the full harmonic field')


if __name__=='__main__':main()
