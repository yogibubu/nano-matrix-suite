"""Rates on the frozen native H3 ZAFF reconstruction, physical metric only.

Every potential evaluation is on the resident fitted field. No reference PES
or electronic backend is called. Partial failures remain explicit records.
"""
import sys,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from scipy.integrate import quad as quad
from scipy.optimize import minimize_scalar as minimize_scalar
from scipy.constants import h as h,k as k,atomic_mass as atomic_mass
from qualify_pollak_native_zaff import run as load_native
from qualify_irc_hessian_refinement import xyz,D,CM
from bkmp3_collinear import MASS_H,metric,json_value,potential_jet,PUBLISHED as PUBLISHED
from matrix_gf.primitive_reparametrization import PrimitiveReparametrization
from matrix_kinetics.advanced_tunneling import SCTPath as SCTPath,kinetic_scale_cm,HC_OVER_KB_CM_K as HC_OVER_KB_CM_K
from matrix_kinetics import ActionLogitCurve as ActionLogitCurve,PollakC1Continuation as PollakC1Continuation,miller_action_decomposition
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_vpt2
from matrix_trinity.transition_state import TransitionStateField,solve_transition_state_normal_form
OUT=ROOT/'docs/reports/native_zaff_pollak_rates_20261025'


def transverse(field,q,B,*,radius=.4):
    """One intrinsic inverse-distance surface with its induced kinetic jet."""
    p=field(xyz(q));g=D.T@p.gradient_hartree_per_bohr;H=D.T@p.hessian_hartree_per_bohr2@D
    chart=PrimitiveReparametrization(('inverse_distance',)*2,tuple(q));der=chart.inverse_derivatives()
    F2=float(B@(H+np.diag(g*der[1]))@B)
    if F2<=0:raise ValueError('nonpositive intrinsic transverse curvature')
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
    w=np.sqrt(F2)*HESSIAN_EIGENVALUE_TO_CM
    length=radius*np.sqrt(kinetic_scale_cm()/w);nodes=np.linspace(-1,1,13)
    residual=np.array([field.energy(xyz(chart.inverse(B*length*t)))-p.energy_hartree
        -(g@B)*length*t-.5*F2*(length*t)**2 for t in nodes])
    co=np.linalg.lstsq(np.array([nodes**3,nodes**4]).T,residual,rcond=None)[0]
    C=6*co[0]/length**3;Q=24*co[1]/length**4
    cov=np.linalg.inv(metric([MASS_H]*3));v1=der[1]*B*B;v2=der[2]*B**3
    dg=2*v1@cov@B;ddg=2*v2@cov@B+2*v1@cov@v1
    G1=-dg;G2=2*dg*dg-ddg;U=kinetic_scale_cm()*(ddg/8-7*dg*dg/32)
    source=SonicVPT2Input(np.array([[F2]]),np.full((1,)*3,C),np.full((1,)*4,Q),
        np.ones((1,1)),np.full((1,)*3,G1),np.full((1,)*4,G2),U,'complete')
    pt=solve_sonic_vpt2(source)
    hold=np.linspace(-.94,.94,16)
    values=np.array([field.energy(xyz(chart.inverse(B*length*t)))-p.energy_hartree
        -(g@B)*length*t-.5*F2*(length*t)**2 for t in hold])
    error=float(max(abs(values-co[0]*hold**3-co[1]*hold**4))*CM)
    return dict(zpe_cm=pt.zero_point_cm,frequency_cm=w,x_cm=pt.x_matrix_cm[0,0],
        fundamental_cm=pt.fundamentals_cm[0],holdout_error_cm=error,
        scaled_f3_cm=C*(kinetic_scale_cm()/w)**1.5*CM,
        scaled_f4_cm=Q*(kinetic_scale_cm()/w)**2*CM)


def run():
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();raw=load_native(return_model=True)
    model=raw['model'];q=raw['coordinates'];trace=raw['trace'];inv=raw['inverse_root_metric'];root=raw['root_metric']
    parent=model.parent.fields[1];ts=trace(0.)
    jets,res=potential_jet(lambda x:parent.energy(xyz(x)),ts,.025)
    _,H,C,Q=jets;nf=solve_transition_state_normal_form(TransitionStateField.from_trinity(
        SonicVPT2Input(H,C,Q,metric([MASS_H]*3),np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete'),
        barrier_energy_cm=parent.energy(xyz(ts))*CM,basis_id='native-H3-ZAFF-TS'))
    result=dict(schema='matrix.native_zaff_pollak_rates.v1',
        surface='three native ZAFF fields with four frozen intermediate Hessians',
        SCT_effective_mass_used=False,new_electronic_points=0,new_reference_PES_calls=0,
        machine='local laptop',native_saddle_scalar=miller_action_decomposition(nf,[0])['quantum_shift_cm'],
        transverse_controls={},rates_computed=False)
    def save():
        result['elapsed_seconds']=time.perf_counter()-start
        (OUT/'qualification.json').write_text(json.dumps(json_value(result),indent=2)+'\n')
    for radius in [.25,.4]:
        rows=[]
        for i,z in enumerate(q):
            d=z[1]-z[0];v=inv@trace(d,1);v/=np.linalg.norm(v);B=root@np.array([-v[1],v[0]])
            data=transverse(model,z,B,radius=radius);data['bonds_bohr']=z;rows.append(data)
        result['transverse_controls'][str(radius)]=rows
        print('radius',radius,'ZPE range',[min(r['zpe_cm'] for r in rows),max(r['zpe_cm'] for r in rows)],
            'holdout',max(r['holdout_error_cm'] for r in rows),flush=True);save()
    result['probe_finished']=True;save();return raw,nf,result

if __name__=='__main__':run()
