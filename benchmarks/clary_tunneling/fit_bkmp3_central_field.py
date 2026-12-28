"""Finite-region quartic fields: validate energies, not nonexistent raw F4 limits.

Quadratic terms use the independently convergent C2 saddle Hessian. Higher
coefficients are least-squares effective cubic/quartic coefficients in the
symmetric (u) and antisymmetric (v) bond displacements. Exact exchange parity
is enforced; no quantum rate is used as a fit target. Independent off-grid
energies and window changes qualify or reject the field.
"""
import itertools,json,math
import numpy as np
from bkmp3_collinear import (
    BKMP3,
    CM_PER_HARTREE,
    MASS_H,
    REPORT,
    json_value,
    metric,
)
from matrix_trinity.transition_state import TransitionStateField,solve_transition_state_normal_form,transition_state_channel_matrix
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.transition_state_coordinates import modalize_transition_state


def finite_field(pes,width):
    q=pes.saddle();E=pes(q)
    H=2*pes.hessian(q,1e-5)-pes.hessian(q,2e-5)
    # u=(dr1+dr2)/2, v=(dr1-dr2)/2; interchange reverses v.
    powers=[(3,0),(1,2),(4,0),(2,2),(0,4)]
    grid=np.array(list(itertools.product(np.linspace(-1,1,11),repeat=2)))
    B=np.array([[.5,.5],[.5,-.5]])
    def design(nodes):return np.array([[u**i*v**j for i,j in powers] for u,v in nodes])
    def residual(nodes):
        dr=width*nodes@np.array([[1.,1.],[1.,-1.]])
        return np.array([pes(q+d)-E-.5*d@H@d for d in dr])
    coefficients=np.linalg.lstsq(design(grid),residual(grid),rcond=None)[0]
    C=np.zeros((2,)*3);Q=np.zeros((2,)*4)
    for degree,t in [(3,C),(4,Q)]:
        native=np.zeros((2,)*degree)
        for ids in np.ndindex(native.shape):
            i,j=degree-sum(ids),sum(ids)
            if (i,j) in powers:native[ids]=coefficients[powers.index((i,j))]*math.factorial(i)*math.factorial(j)/width**degree
        args=[native,list(range(degree))]
        for k in range(degree):args.extend([B,[k,degree+k]])
        t[:]=np.einsum(*args,list(range(degree,2*degree)))
    check=np.array(list(itertools.product(np.linspace(-.97,.97,14),repeat=2)))
    error=(design(check)@coefficients-residual(check))*CM_PER_HARTREE
    return (H,C,Q),dict(half_width_u_v_bohr=width,training_points=len(grid),independent_points=len(check),
        maximum_holdout_energy_error_cm=float(max(abs(error))),rms_holdout_energy_error_cm=float(np.sqrt(np.mean(error**2))),
        energy_tolerance_cm=10.,energy_control_passed=bool(max(abs(error))<=10.),ordinary_Taylor_derivatives_claimed=False)


def normal_form(pes,width,masses,label):
    (H,C,Q),control=finite_field(pes,width)
    source=SonicVPT2Input(H,C,Q,metric(masses),np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete')
    w,cubic,quartic,g1,g2=modalize_transition_state(source)
    cubic=sum(cubic.transpose(p) for p in itertools.permutations(range(3)))/6
    quartic=sum(quartic.transpose(p) for p in itertools.permutations(range(4)))/24
    _,minimum=pes.minimum()
    nf=solve_transition_state_normal_form(TransitionStateField(w,cubic,quartic,g1,g2,0.,'complete',
        (pes(pes.saddle())-minimum)*CM_PER_HARTREE,label))
    values=np.array([transition_state_channel_matrix(nf,I,[[0]])[0,0].real for I in [-1.,0.,1.]])
    control.update(signed_frequencies_cm=w,ground_channel_A_cm=values[1],
        ground_channel_B_cm=(values[2]-values[0])/2,ground_channel_C_cm=(values[2]+values[0]-2*values[1])/2)
    return nf,control


def run():
    pes=BKMP3();out={}
    for label,masses in [('HHH',[MASS_H]*3),('DHH',[2*MASS_H,MASS_H,MASS_H])]:
        rows=[]
        for width in [.06,.1,.14,.18,.22]:
            _,row=normal_form(pes,width,masses,'BKMP3:finite:'+label)
            rows.append(row);print(label,row,flush=True)
        out[label]=rows
    (REPORT/'finite_central_fields.json').write_text(json.dumps(json_value(dict(
        schema='matrix.bkmp3.finite_quartic_fields.v1',source_modified=False,controls=out,
        scope='effective finite-region fields; no claim of a convergent raw fourth derivative')),indent=2)+'\n')
    return out

if __name__=='__main__':run()
