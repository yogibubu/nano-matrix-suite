"""Compare quartic fits in R, scaled 1/R and Morse variables at identical points.

The physical PES samples, holdouts, fixed quadratic field and energy tolerance
are shared. Every nonlinear field carries transformed G/G1/G2 and the scalar
from the flat-measure unitary coordinate change. Refitting a truncated field
is distinguished from exact transformation of one fixed local Hamiltonian.
"""
import itertools,json,math
import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from bkmp3_collinear import (
    BKMP3,
    CM_PER_HARTREE,
    MASS_H,
    REPORT,
    SOURCE_SHA256,
    json_value,
    metric,
)
from fit_bkmp3_central_field import finite_field
from matrix_gf.primitive_reparametrization import PrimitiveReparametrization
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm,HC_OVER_KB_CM_K
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.transition_state_coordinates import modalize_transition_state
from matrix_trinity.transition_state import TransitionStateField,solve_transition_state_normal_form,transition_state_channel_matrix


def field_in_chart(pes,width,chart):
    r=pes.saddle();origin=pes(r)
    H=2*pes.hessian(r,1e-5)-pes.hessian(r,2e-5)
    powers=[(3,0),(1,2),(4,0),(2,2),(0,4)]
    def physical(nodes):return r+width*nodes@np.array([[1.,1.],[1.,-1.]])
    def design_and_residual(nodes):
        points=physical(nodes);q=chart.forward(points)
        uv=q@np.array([[.5,.5],[.5,-.5]])/width
        A=np.array([[u**i*v**j for i,j in powers] for u,v in uv])
        y=np.array([pes(x)-origin-.5*z@H@z for x,z in zip(points,q)])
        return A,y
    train=np.array(list(itertools.product(np.linspace(-1,1,11),repeat=2)))
    A,y=design_and_residual(train);coeff=np.linalg.lstsq(A,y,rcond=None)[0]
    check=np.array(list(itertools.product(np.linspace(-.97,.97,14),repeat=2)))
    B,yc=design_and_residual(check);error=(B@coeff-yc)*CM_PER_HARTREE
    change=np.array([[.5,.5],[.5,-.5]]);jets={2:H}
    for degree in [3,4]:
        t=np.zeros((2,)*degree)
        for ids in np.ndindex(t.shape):
            ij=degree-sum(ids),sum(ids)
            if ij in powers:t[ids]=coeff[powers.index(ij)]*math.factorial(ij[0])*math.factorial(ij[1])/width**degree
        args=[t,list(range(degree))]
        for k in range(degree):args.extend([change,[k,degree+k]])
        jets[degree]=np.einsum(*args,list(range(degree,2*degree)))
    return jets,dict(physical_half_width_u_v_bohr=width,maximum_holdout_energy_error_cm=float(max(abs(error))),
        rms_holdout_energy_error_cm=float(np.sqrt(np.mean(error**2))),energy_control_passed=bool(max(abs(error))<=10.),
        training_points=121,independent_points=196)


def solve(jets,G,G1,G2,U,pes,label):
    source=SonicVPT2Input(jets[2],jets[3],jets[4],G,G1,G2,U,'complete')
    w,C,Q,g1,g2=modalize_transition_state(source)
    C=sum(C.transpose(p) for p in itertools.permutations(range(3)))/6
    Q=sum(Q.transpose(p) for p in itertools.permutations(range(4)))/24
    _,minimum=pes.minimum()
    return solve_transition_state_normal_form(TransitionStateField(w,C,Q,g1,g2,U,'complete',
        (pes(pes.saddle())-minimum)*CM_PER_HARTREE,label))


def coefficients(nf):
    E=np.array([transition_state_channel_matrix(nf,I,[[0]])[0,0].real for I in [-1.,0.,1.]])
    return np.array([E[1],(E[2]-E[0])/2,(E[2]+E[0]-2*E[1])/2])


def morse_scale(pes):
    r,_=pes.minimum();dx=np.linspace(-.03,.03,17)
    coeff=np.polynomial.polynomial.polyfit(dx/.03,[pes([r+x,30.]) for x in dx],8)
    H=2*coeff[2]/.03**2;C=6*coeff[3]/.03**3
    alpha=-C/(3*H)
    if not alpha>0:raise ValueError('reactant potential does not supply a positive Morse scale')
    return float(alpha)


def run():
    pes=BKMP3();r=tuple(pes.saddle());alpha=morse_scale(pes)
    out=dict(schema='matrix.bkmp3.primitive_fit_comparison.v1',source_sha256=SOURCE_SHA256,
        samples='identical physical R points for every chart, both training and independent holdouts',
        no_quantum_rate_fitting=True,energy_tolerance_cm=10.,morse_alpha_inverse_bohr=alpha,
        coordinate_gauge='scaled maps with unit tangent at saddle',
        morse_scale_source='third/quadratic derivative ratio of isolated reactant H2 potential',isotopes={})
    for label,masses in [('HHH',[MASS_H]*3),('DHH',[2*MASS_H,MASS_H,MASS_H])]:
        rows={};G=metric(masses);basejets,_=finite_field(pes,.14)
        old=solve(dict(zip([2,3,4],basejets)),G,np.zeros((2,)*3),np.zeros((2,)*4),0.,pes,label)
        for name,kind in [('R','linear'),('inverse_R','inverse_distance'),('Morse','morse_stretch')]:
            chart=PrimitiveReparametrization((kind,)*2,r,(alpha,)*2)
            g,g1,g2,shift=chart.transform_metric_jet(G);U=shift*kinetic_scale_cm()
            _,H,C,Q=chart.transform_potential_jet(np.zeros(2),*basejets)
            same=solve({2:H,3:C,4:Q},g,g1,g2,U,pes,label)
            equivalence=float(max(abs(coefficients(same)-coefficients(old))))
            controls=[]
            for width in [.06,.1,.14,.18,.20,.21,.22,.26,.3]:
                jets,control=field_in_chart(pes,width,chart)
                nf=solve(jets,g,g1,g2,U,pes,label);a,b,c=coefficients(nf)
                flux=[]
                for T in [200.,300.,600.]:
                    if min(b-abs(c)*.5,b+abs(c)*.5)<=0:raise ValueError('finite diagnostic action interval is not monotone')
                    beta=HC_OVER_KB_CM_K/T
                    flux.append(quad(lambda I:(b+2*c*I)*expit(2*np.pi*I)*np.exp(-beta*(a+b*I+c*I*I)),
                        -.25,.25,epsabs=1e-30,epsrel=1e-10)[0])
                control.update(ground_A_cm=a,ground_B_cm=b,ground_C_cm=c,
                    finite_ground_flux_energy_integral=flux)
                controls.append(control)
            rows[name]=dict(metric_first_retained=True,metric_second_retained=True,scalar_shift_cm=U,
                exact_transformed_reference_coefficient_error_cm=equivalence,controls=controls)
        out['isotopes'][label]=rows
    out['finite_flux_scope']=dict(action_interval=[-.25,.25],temperatures_K=[200.,300.,600.],
        interpretation='local ground-channel integral only; not full physical thermal rates')
    (REPORT/'primitive_fit_comparison.json').write_text(json.dumps(json_value(out),indent=2)+'\n')
    for chart,row in out['isotopes']['HHH'].items():
        print(chart,'covariance',row['exact_transformed_reference_coefficient_error_cm'])
        for r in row['controls']:print(r['physical_half_width_u_v_bohr'],r['maximum_holdout_energy_error_cm'],r['ground_A_cm'],r['ground_B_cm'],r['ground_C_cm'])
    return out

if __name__=='__main__':run()
