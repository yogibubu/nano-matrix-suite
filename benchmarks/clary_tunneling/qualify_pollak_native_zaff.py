"""Replay frozen native ZAFF fields into the shared physical-metric action adapter.

No PES callback, no new electronic/gradient/Hessian observations. This tests
an electronic-barrier action on the archived IRC, NOT a complete rate or an
anharmonic adiabatic channel. The archived reference energies are controls.
"""
import json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.integrate import cumulative_trapezoid
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from qualify_irc_hessian_refinement import (load_fields, NativeReactionChart,
    NativeBondSupport, chart_observation, D, xyz, coordinate, CM, ANG, BASE)
from matrix_architect import (IRCZAFFWeights, IRCZAFFBlend, ProtectedIRCCoefficientFunction,
    IRCTransverseRefinedZAFF, fit_irc_coefficient_curve)
from matrix_kinetics import ActionLogitCurve
from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from bkmp3_collinear import metric,MASS_H
OUT=ROOT/'docs/reports/pollak_sct_matching_20261025'


def run(*, return_model=False):
    archive=json.loads((ROOT/'docs/reports/irc_zaff_hessian_refinement_20261025/qualification.json').read_text())
    original=json.loads((BASE/'qualification.json').read_text()); data=np.load(BASE/'controls.npz')
    nodes=data['training_bonds_bohr'];check=data['heldout_bonds_bohr'];ref=data['training_reference_energy_Eh']
    physical=np.load(ROOT/'docs/reports/bkmp3_tunneling_20261024/path_fields.npz')['HHH_coords_bohr']
    d=physical[:,1]-physical[:,0];order=np.argsort(d);trace=make_interp_spline(d[order],physical[order],k=5)
    chart=NativeReactionChart(physical);s=np.array(archive['coefficient_positions'])
    alpha=original['local_fields'][1]['native_radial_parameters'][0]['ALPHA']*ANG
    support=NativeBondSupport(nodes[12],np.max(abs(nodes-nodes[12]),axis=0)+1/alpha)
    weights=IRCZAFFWeights(**{k:v for k,v in archive['weights'].items() if k!='schema'})
    parent=IRCZAFFBlend(load_fields(original,ref),weights,coordinate)
    slopes={int(k):np.asarray(v) for k,v in archive['physical_gradient_slope_targets'].items()}
    gradient,_=fit_irc_coefficient_curve(s,np.array(archive['physical_gradient_targets']),first_derivatives=slopes)
    curvature,_=fit_irc_coefficient_curve(np.array(archive['quadratic_positions']),np.array(archive['physical_curvature_targets']))
    @lru_cache(maxsize=4096)
    def coeff(value):
        q=trace(value);_,j,h=chart.bond_jet(q);point=parent(xyz(q))
        g,H=chart_observation(D.T@point.gradient_hartree_per_bohr,D.T@point.hessian_hartree_per_bohr2@D,j,h)
        w,wg,_=support.bond_jet(q);gz=np.linalg.solve(j.T,wg)
        a=(float(gradient(value))-g[1])/w
        b=(float(curvature(value))-H[1,1]-2*gz[1]*a)/w
        return np.array([a]),np.array([[b]])
    kwargs=dict(protected_positions=s[[0,12,24]],protection_radius=archive['protected_radius_bohr'])
    model=IRCTransverseRefinedZAFF(parent,chart,
        ProtectedIRCCoefficientFunction(lambda x:coeff(x)[0],(1,),**kwargs),
        ProtectedIRCCoefficientFunction(lambda x:coeff(x)[1],(1,1),**kwargs),support,transverse_radius=1.)
    q=np.vstack([nodes,check]);refE=np.r_[ref,data['heldout_reference_energy_Eh']]
    order=np.argsort(q[:,1]-q[:,0]);q=q[order];refE=refE[order];param=q[:,1]-q[:,0]
    eg,U=np.linalg.eigh(metric([MASS_H]*3));root=(U*np.sqrt(eg))@U.T;inv=(U/np.sqrt(eg))@U.T
    v1=np.array([inv@trace(x,1) for x in param]);v2=np.array([inv@trace(x,2) for x in param])
    norm=np.linalg.norm(v1,axis=1);tangent=v1/norm[:,None]
    curve=(v2-tangent*np.sum(tangent*v2,axis=1)[:,None])/norm[:,None]**2
    curv=np.linalg.norm(curve,axis=1)
    arc=cumulative_trapezoid(norm,param,initial=0.);arc-=arc[np.argmin(abs(param))]
    values=[];frequencies=[]
    for position,t in zip(q,tangent):
        p=model(xyz(position));H=root@D.T@p.hessian_hartree_per_bohr2@D@root
        normal=np.array([-t[1],t[0]]);k=float(normal@H@normal)
        if k<=0:raise ValueError('native reconstructed surface has unstable transverse curvature')
        values.append(p.energy_hartree*CM);frequencies.append(np.sqrt(k)*HESSIAN_EIGENVALUE_TO_CM)
    values=np.array(values);freq=np.array(frequencies)
    turning=np.sqrt(kinetic_scale_cm()/freq);a=curv*turning
    mass=np.exp(np.minimum(-2*a-a*a+np.gradient(turning,arc,edge_order=2)**2,0.))
    path=SCTPath(arc,values,mass,turning,curv,'electronic_barrier_action_control',
        'frozen-native-ZAFF-three-fields-four-Hessians','curvilinear_surface',True)
    reference=SCTPath(arc,refE*CM,mass,turning,curv,'electronic_barrier_action_control',
        'archived-reference-same-native-mass','curvilinear_surface',True)
    floor=max(values[0],values[-1],refE[0]*CM,refE[-1]*CM);top=min(max(values),max(refE*CM))
    energy=floor+(top-floor)*np.array([.1,.3,.6,.9])
    source=ActionLogitCurve.from_physical_path(path,energy);control=ActionLogitCurve.from_physical_path(reference,energy)
    error=values-refE*CM
    result=dict(schema='matrix.pollak.native_zaff_physical_action.v1',frozen_geometries=len(q),
        new_PES_calls=0,new_electronic_points=0,new_reference_Hessians=0,
        maximum_archived_energy_error_cm=float(max(abs(error))),
        minimum_native_transverse_frequency_cm=float(min(freq)),
        energy_cm=energy, native_logit=source.logits,reference_logit_same_mass=control.logits,
        maximum_action_logit_difference=float(max(abs(source.logits-control.logits))),
        native_surface_E_G_H_used=True, SCT_effective_mass_used=False,
        tunneling_model='native fitted potential with physical kinetic metric',reference_source='existing archived energy controls only',
        anharmonic_adiabatic_channel=False,complete_rate_qualification=False,
        limitation='electronic-action adapter check on frozen IRC; full transverse VPT2 and relaxed native IRC not asserted')
    # Extract the Pollak scalar from the protected TS FIELD, never from the
    # sparsely fitted IRC energy curve. Model-only finite jets are independent
    # of any new reference electronic points.
    from bkmp3_collinear import potential_jet
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_trinity.transition_state import TransitionStateField, solve_transition_state_normal_form
    from matrix_gf.primitive_reparametrization import PrimitiveReparametrization
    from matrix_kinetics import miller_action_decomposition
    ts_parent=parent.fields[1];ts=trace(0.);local=[]
    for step in [.015,.025,.04]:
        jets,residual=potential_jet(lambda z:ts_parent.energy(xyz(z)),ts,step)
        g,H,C,Q=jets;G=metric([MASS_H]*3)
        source=SonicVPT2Input(H,C,Q,G,np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete')
        nf=solve_transition_state_normal_form(TransitionStateField.from_trinity(source,
            barrier_energy_cm=ts_parent.energy(xyz(ts))*CM,basis_id='native-ZAFF-TS'))
        row=miller_action_decomposition(nf,[0])
        chart_local=PrimitiveReparametrization(('inverse_distance',)*2,tuple(ts))
        _,Hi,Ci,Qi=chart_local.transform_potential_jet(g,H,C,Q)
        Gi,G1,G2,U=chart_local.transform_metric_jet(G)
        inner=SonicVPT2Input(Hi,Ci,Qi,Gi,G1,G2,U*kinetic_scale_cm(),'complete')
        nfi=solve_transition_state_normal_form(TransitionStateField.from_trinity(inner,
            barrier_energy_cm=ts_parent.energy(xyz(ts))*CM,basis_id='native-ZAFF-TS-inverse-R'))
        ri=miller_action_decomposition(nfi,[0])
        local.append(dict(model_derivative_step_bohr=step, model_polynomial_residual_cm=residual*CM,
            quantum_scalar_cm=row['quantum_shift_cm'], internal_quantum_scalar_cm=ri['quantum_shift_cm'],
            scalar_coordinate_difference_cm=ri['quantum_shift_cm']-row['quantum_shift_cm'],
            quantum_A_B_C_cm=[row['quantum_channel'].A_cm,row['quantum_channel'].B_cm,row['quantum_channel'].C_cm]))
    spread=float(np.ptp([row['quantum_scalar_cm'] for row in local]))
    result.update(protected_TS_scalar_controls=local, protected_TS_scalar_spread_cm=spread,
        scalar_extraction_from_native_field_passed=bool(spread<.01 and max(abs(row['scalar_coordinate_difference_cm']) for row in local)<.01))
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        raise TypeError(type(x).__name__)
    (OUT/'native_zaff_adapter.json').write_text(json.dumps(result,default=convert,indent=2)+'\n')
    if return_model:
        return dict(model=model, trace=trace, root_metric=root, inverse_root_metric=inv,
                    coordinates=q, arc=arc, values=values, mass=mass, result=result)
    print(json.dumps(result,default=convert,indent=2))
    return result

if __name__=='__main__':run()
