"""Matched full/model parent VPT2 alpha fields, with all 21 modes retained."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_variational'));sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_dvr.internal_tree import EckartInternalTreeEmbedding
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.periodic_fields import PeriodicVectorField
from matrix_dvr.periodic_continuation import ContinuedPeriodicVectorField,PeriodicEnvelopeMap
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.field_continuation import SmoothEnvelopeBath,SmoothEnvelopeMap
from matrix_dvr.bath_reparameterization import ReparameterizedBath
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_trinity.coupled_bath_galerkin import rotational_metric_linear_completion
from matrix_trinity.rectilinear_rovibrational import rectilinear_alpha_constants,contract_hybrid_deltavib
from matrix_trinity.saddle_rovibrational import modal_alpha_constants
from matrix_trinity.sonic_rovibrational import _ROTATIONAL_METRIC_CM
from matrix_rovib.vibin import modes_from_hessian
from matrix_rovib.isotopic_cubic import rovibrational_kinematics_from_modes
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_chem import BOHR_TO_ANGSTROM


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific contraction only')
    source=ROOT/'analytic_4D';out=ROOT/'global_angular_chart';cfg=np.load(source/'native_source.npz');mass=cfg['masses_amu']
    chart=RetainedBathInternalTreeChart.from_dict(json.loads((out/'retained_bath_continued_margin0p1.json').read_text()))
    smith=build_eckart_constrained_gic_chart(read_gic_definition_from_xyzin(ROOT/'smith.xyzin'),cfg['reference_A'],mass)
    embedding=EckartInternalTreeEmbedding(chart.path.tree,cfg['reference_A'],mass,smith.rigid_constraint_rows)
    sample=np.load(out/'analytic_transport_samples.npz');extent=np.max(abs(sample['q']),axis=0)
    base=HermiteQuadraticBath.from_dict(json.loads((source/'hermite_bath_model_positions.json').read_text()))
    argument=ContinuedPeriodicVectorField(PeriodicVectorField.from_dict(json.loads((out/'active_argument_degree10.json').read_text())),PeriodicEnvelopeMap(extent,.1))
    bath=ReparameterizedBath(SmoothEnvelopeBath(base,SmoothEnvelopeMap(base.scale,.1)),argument)
    values=bath.evaluate(np.zeros((1,4)),second=True);path=chart.path
    internal=chart.internal_jet(np.zeros(4));jet=embedding.cartesian_jet(path.reference_values,internal['first'],internal['second'])
    metric=cartesian_internal_rotation_metric(jet['geometry_A'],mass,jet['tangent'].reshape(9,3,21),jet['second'].reshape(9,3,21,21))
    second=eckart_rotational_metric_second(jet['geometry_A'],mass,jet['tangent'].reshape(9,3,21),jet['second'].reshape(9,3,21,21))
    Ti=np.eye(24);Ti[4:21,:4]=-values['response_first'][0];G0=Ti@metric['kinetic_cm']@Ti.T
    G1=np.zeros((24,24,21))
    for i in range(4):
        T1=np.zeros((24,24));T1[4:21,:4]=-values['response_second'][0,:,:,i]
        G1[:,:,i]=T1@metric['kinetic_cm']@Ti.T+Ti@metric['kinetic_first_cm'][:,:,i]@Ti.T+Ti@metric['kinetic_cm']@T1.T
    for i in range(4,21):
        transformed=Ti@metric['kinetic_first_cm'][:,:,i]@Ti.T
        G1[:21,21:,i]=transformed[:21,21:];G1[21:,:21,i]=transformed[21:,:21];G1[21:,21:,i]=transformed[21:,21:]
    vertex=np.einsum('ai,ijb,kj->akb',Ti,metric['kinetic_first_cm'][:,:,4:21],Ti)[:21,21:,:].transpose(0,2,1)[None]
    R2=second['rotational_second_cm'].copy()
    completion=rotational_metric_linear_completion(G0[None,:21,:21],vertex)[0]
    R2[:,:,4:,4:]=completion.transpose(2,3,0,1)
    potential=DampedPeriodicHermiteSurface.from_dict(json.loads((out/'damped_periodic_case9.json').read_text()))
    H=np.zeros((21,21));Hb=values['hessian'][0];dg=values['force_first'][0]
    H[:4,:4]=potential.baseline.reference_hessian-dg.T@np.linalg.solve(Hb,dg);H[4:,4:]=Hb
    F3=np.zeros((21,21,21))
    for a in range(4):
        F3[4:,4:,a]=values['hessian_first'][0,:,:,a]
        F3[4:,a,4:]=values['hessian_first'][0,:,:,a]
        F3[a,4:,4:]=values['hessian_first'][0,:,:,a]
    L=np.linalg.cholesky(G0[:21,:21]);e,U=np.linalg.eigh(L.T@H@L);w=np.sign(e)*np.sqrt(abs(e))
    A=L@U/np.sqrt(abs(w))[None,:];inverse=np.linalg.inv(A);P=np.eye(24);P[:21,:21]=inverse
    modalG0=P@G0@P.T;modalG1=np.einsum('ai,ijk,bj,kc->abc',P,G1,P,A,optimize=True)
    modalG2=np.zeros((24,24,21));modalG2[21:,21:]=np.einsum('abij,ik,jk->abk',R2,A,A,optimize=True)
    modalF3=np.einsum('ijk,ia,jb,kc->abc',F3,A,A,A,optimize=True)
    model=modal_alpha_constants(w,modalF3,modalG1[:21,:21],modalG0,modalG1,modalG2)
    # The full field is transformed algebraically; F4 stays in the archive.
    parent=np.load(ROOT/'parent_cartesian_field.npz');xyz=parent['coordinates_angstrom'];F2=parent['F2'];Fcart=parent['F3']
    fw,modes=modes_from_hessian(mass,F2[np.tril_indices(27)],xyz)
    cart=modes.reshape(21,27).T/np.sqrt(np.repeat(mass,3))[:,None]
    cubic=np.einsum('ijk,ia,jb,kc->abc',Fcart,cart,cart,cart,optimize=True)
    full=rectilinear_alpha_constants(xyz,mass,modes,fw,cubic)
    scales=np.sqrt(_ROTATIONAL_METRIC_CM/abs(fw));reduced=cubic*CM_PER_HARTREE*np.einsum('i,j,k->ijk',scales,scales,scales)
    replay=modal_alpha_constants(fw,reduced,np.zeros((21,21,21)),full.metric_zero_cm,full.metric_first_cm,full.metric_second_diagonal_cm)
    # Independent reference curvature comparison against the existing
    # rectilinear inverse-metric differentiation, in its principal frame.
    kin=rovibrational_kinematics_from_modes(xyz,mass,modes)
    D=kin.modes_principal_mw.transpose(1,2,0)/np.sqrt(mass)[:,None,None]*scales[None,None,:]*float(BOHR_TO_ANGSTROM)
    analytic=eckart_rotational_metric_second(kin.coordinates_principal_A,mass,D,np.zeros((9,3,21,21)))
    diagonal=np.diagonal(analytic['rotational_second_cm'],axis1=2,axis2=3)
    curvature_error=float(np.max(abs(diagonal-full.metric_second_diagonal_cm[21:,21:])))
    alpha_replay_error=float(np.max(abs(replay['alpha_MHz']-full.alpha_mhz)))
    frequency_error=float(np.max(abs(w-fw)))
    if alpha_replay_error>1e-6 or curvature_error>1e-9 or frequency_error>.01:
        raise ValueError(f'Matched parent audit failed: alpha={alpha_replay_error}, curvature={curvature_error}, frequency={frequency_error}')
    omitted=tuple(int(i) for i in np.flatnonzero(fw<0))
    hybrid=contract_hybrid_deltavib(full.alpha_mhz,omitted_diagonal_modes=omitted,model_alpha_mhz=model['alpha_MHz'],additive_dvr_mhz=np.zeros(3))
    np.savez_compressed(out/'matched_parent_counterterm.npz',full_alpha_MHz=full.alpha_mhz,model_alpha_MHz=model['alpha_MHz'],
        frequencies_full_cm=fw,frequencies_model_cm=w,model_G0=G0,model_G1=G1,model_RR_second=R2,
        model_force_H=H,model_force_C=F3,model_to_modal=A,omitted_observable_rows=np.array(omitted),
        retained_full_minus_model_MHz=hybrid['retained_vpt2_mhz'],equilibrium_ABC_MHz=model['equilibrium_B_MHz'])
    mask=np.ones(21,bool);mask[list(omitted)]=False
    report=dict(schema='matrix.benchmark.matched_parent_counterterm.v1',new_QM=0,full_modes=21,field_modes_removed=False,
        field_F4_preserved_shape=list(parent['F4'].shape),field_sha256=hashlib.sha256((ROOT/'parent_cartesian_field.npz').read_bytes()).hexdigest(),
        omitted_diagonal_rows_at_observable_only=list(omitted),signed_frequencies_cm=fw.tolist(),maximum_frequency_difference_cm=frequency_error,
        rectilinear_alpha_replay_error_MHz=alpha_replay_error,analytic_rotational_curvature_error_cm=curvature_error,
        full_retained_VPT2_MHz=(-.5*full.alpha_mhz[mask].sum(axis=0)).real.tolist(),
        model_retained_VPT2_MHz=(-.5*model['alpha_MHz'][mask].sum(axis=0)).real.tolist(),
        retained_full_minus_model_MHz=hybrid['retained_vpt2_mhz'].tolist(),
        model_definition='Same centered quadratic bath, frozen vibrational bath metric and linear-vertex rotational completion as the variational owner',
        final_DeltaVib_ready=False,spectral_convergence_still_required=True)
    (out/'matched_parent_counterterm.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
