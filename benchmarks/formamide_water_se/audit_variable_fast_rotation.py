"""Evaluate pure-fast local VPT2 rotation on the frozen angular mean model.

No parameter is fitted to spectroscopy. The local positive Hessian and exact
physical metric vary; the complete reference pure-fast cubic is transported
as a fixed native tensor. Reference subtraction prevents double counting.
"""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific contraction only')
    root=ROOT/'eckart_physical_mean_bath';source=np.load(ROOT/'analytic_4D/native_source.npz');mass=np.array(json.loads((ROOT/'isotopologues.json').read_text())['mass_sets']['parent']);ref=source['reference_A']
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));model=base.PeriodicQuadraticBath.from_dict(json.loads((root/'d4_l0.4_r1e-06.json').read_text()));metadata=json.loads((root/'coordinates.json').read_text());reference=np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz');C=reference['reference_C_full'][4:19,4:19,4:19]
    folder=root/'parent/P4_q11_k3_w33_M80';f=np.load(folder/'fields.npz');states=np.load(folder/'Q12_states.npz');basis=base.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,4,[11]*3,3,33);q=basis['points'];center=np.argmin(np.linalg.norm(q,axis=1));weighted=orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(f['volume']-f['volume'][center]));wave=weighted['values']@states['active_expansion']@states['vectors'][:,0].reshape(80,91);rho=np.sum(abs(wave)**2,axis=1)
    top=np.argsort(rho)[-48:];source_q=np.load(root/'source.npz')['q'];points=np.vstack([np.zeros((1,4)),source_q[1:],q[top]])
    v=model.evaluate(points);partition=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]);partition['bath_order']=metadata['bath_order'];jets=mean_tree_bath_jets(chart.path,points,v['response'],v['response_first'],partition)
    tensors=[];minimum_frequencies=[]
    for k,point in enumerate(points):
        x=jets['geometry_A'][k];D=jets['first'][k].reshape(9,3,21);DD=jets['second'][k].reshape(9,3,21,21);local=base.mass_eckart_cartesian_jet(x,x,mass,D[:,:,6:],DD[:,:,6:,6:]);metric=base.cartesian_internal_rotation_metric(local['coordinates_angstrom'],mass,local['tangents'],local['second_derivatives']);R2=eckart_rotational_metric_second(local['coordinates_angstrom'],mass,local['tangents'],local['second_derivatives'])['rotational_second_cm'];alpha=alpha_from_coordinate_metric(partition['fast_hessian'][k],C,metric['kinetic_cm'],metric['kinetic_first_cm'],R2);tensor=retained_alpha_tensor(alpha,())
        rotation=base.mass_eckart_cartesian_jet(x,ref,mass,D[:,:,:6])['rotation'];tensor=rotation.T@tensor@rotation;tensors.append(tensor);minimum_frequencies.append(float(alpha['frequencies_cm'].min()))
    tensors=np.array(tensors);changes=tensors-tensors[0];weights=rho[top];mean_top=np.einsum('g,gab->ab',weights,changes[13:])/weights.sum()
    report=dict(reference_fast_tensor_MHz=tensors[0].tolist(),source_diagonal_changes_MHz=np.diagonal(changes[:13],axis1=1,axis2=2).tolist(),top_probability_mass=float(weights.sum()),top_weighted_diagonal_change_MHz=np.diag(mean_top).tolist(),top_minmax_diagonal_change_MHz=[np.diagonal(changes[13:],axis1=1,axis2=2).min(axis=0).tolist(),np.diagonal(changes[13:],axis1=1,axis2=2).max(axis=0).tolist()],minimum_fast_frequency_cm=min(minimum_frequencies),new_QM=0,adopted=False)
    np.savez_compressed(root/'variable_fast_rotation_pilot.npz',q=points,tensor_MHz=tensors,top_weights=weights,minimum_frequencies_cm=minimum_frequencies);base.save(root/'variable_fast_rotation_pilot.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
