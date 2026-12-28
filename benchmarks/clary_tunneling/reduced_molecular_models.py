"""Matched 2D/4D Cartesian and valence reduced molecular Hamiltonians.

These are frozen-bath Eckart-slice models with intrinsic Laplace--Beltrami
quantization. Each chart defines a different nonlinear reduced surface.
Their agreement is not assumed; a 4D model is not a full-dimensional reference.
No full rovibrational pseudopotential or qualified molecular rate is claimed.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from functools import lru_cache
from itertools import product
from math import factorial
import json
import numpy as np
from start_molecular_rates import Surface, modes, MASS_H, CM_KCAL
from h_ch4_internal_path import valence_chart, rigid_basis, adaptive_irc, valence_transverse_modes
from qualify_public_pes import gradient, BOHR_ANG
from scipy.linalg import null_space
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity import TransitionStateField, solve_transition_state_normal_form, transition_state_channel_matrix, transition_state_transmission

REPORT=ROOT/'docs/reports/clary_applications_20261024'
KBOHR=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
KANG=KBOHR*BOHR_ANG**2


def multiindices(n,degree):
    return [a for a in product(range(degree+1),repeat=n) if sum(a)<=degree]


def polynomial_jet(fun,n,radius):
    """Degree-six least squares on a seven-point tensor grid, derivatives to Q4."""
    indices=multiindices(n,6)
    unit=np.array(list(product(np.linspace(-1.,1.,7),repeat=n)))
    vand=np.column_stack([np.prod(unit**a,axis=1) for a in indices])
    origin=fun(np.zeros(n))
    values=np.array([fun(radius*u)-origin for u in unit])
    coef=np.linalg.lstsq(vand,values,rcond=1e-12)[0]
    lookup={a:v/radius**sum(a)*np.prod([factorial(i) for i in a]) for a,v in zip(indices,coef)}
    tensors=[]
    for degree in range(1,5):
        tensor=np.empty((n,)*degree)
        for key in np.ndindex(tensor.shape):
            a=tuple(key.count(i) for i in range(n));tensor[key]=lookup[a]
        tensors.append(tensor)
    return tensors,float(max(abs(vand@coef-values)))


def align_eckart(x,reference,masses):
    center=np.average(reference,axis=0,weights=masses)
    y=x-np.average(x,axis=0,weights=masses);r=reference-center
    u,_,vh=np.linalg.svd((y*masses[:,None]).T@r)
    sign=np.linalg.det(u@vh);u[:,-1]*=sign
    return y@(u@vh)+center


def reduced_embedding(xyz,masses,dimensionless_modes,active,chart_name,internal_chart=None):
    L=dimensionless_modes[:,active]
    if chart_name=='cartesian':return lambda z:xyz+(L@z).reshape(xyz.shape)
    chart=valence_chart(xyz) if internal_chart is None else internal_chart;roots=np.repeat(np.sqrt(masses),3)
    vibration=null_space(rigid_basis(xyz,masses).T)
    horizontal=vibration@(vibration.T@(roots[:,None]*chart.jacobian()))
    directions=np.linalg.pinv(horizontal)@(roots[:,None]*L)
    return lambda z:align_eckart(chart.reconstruct(chart.q+directions@z),xyz,masses)


def metric_jet(embedding,masses,n,step=.015):
    roots=np.repeat(np.sqrt(masses),3)
    @lru_cache(None)
    def metric(point):
        z=np.array(point);dh=2e-4
        J=np.column_stack([(embedding(z+e)-embedding(z-e)).ravel()/(2*dh) for e in np.eye(n)*dh])
        J*=roots[:,None]
        inverse=np.linalg.inv(J.T@J)
        # Preserve the exact metric symmetry before differencing amplifies
        # floating-point inversion asymmetry in larger active spaces.
        return .5*(inverse+inverse.T)
    zero=np.zeros(n);g0=metric(tuple(zero));g1=np.empty((n,)*3);g2=np.empty((n,)*4)
    for i,ei in enumerate(np.eye(n)*step):
        plus,minus=metric(tuple(ei)),metric(tuple(-ei))
        g1[:,:,i]=(plus-minus)/(2*step)
        g2[:,:,i,i]=(plus-2*g0+minus)/step**2
        for j in range(i):
            ej=np.eye(n)[j]*step
            mixed=(metric(tuple(ei+ej))-metric(tuple(ei-ej))-metric(tuple(-ei+ej))+metric(tuple(-ei-ej)))/(4*step**2)
            g2[:,:,i,j]=g2[:,:,j,i]=mixed
    # Half-density representation of the intrinsic Laplace--Beltrami operator.
    cov=np.linalg.inv(g0)
    dl=-np.einsum('ab,bai->i',cov,g1)
    ddl=np.empty((n,n))
    for i in range(n):
        for j in range(n):
            ddl[i,j]=np.trace(cov@g1[:,:,j]@cov@g1[:,:,i])-np.trace(cov@g2[:,:,i,j])
    divergence=sum(g1[i,j,i]*dl[j]+g0[i,j]*ddl[i,j] for i in range(n) for j in range(n))
    scalar=KANG*(divergence/8+dl@g0@dl/32)
    return g0*BOHR_ANG**2,g1*BOHR_ANG**2,g2*BOHR_ANG**2,float(scalar)


def solve_model(pes,xyz,masses,freq,mode_vectors,active,chart,radius,jet_builder=polynomial_jet,internal_chart=None):
    L=mode_vectors/np.repeat(np.sqrt(masses),3)[:,None]*np.sqrt(KANG/abs(freq))[None,:]
    embedding=reduced_embedding(xyz,masses,L,active,chart,internal_chart=internal_chart)
    tensors,residual=jet_builder(lambda z:CM_KCAL*pes(embedding(z)),len(active),radius)
    G,G1,G2,scalar=metric_jet(embedding,masses,len(active))
    field=SonicVPT2Input(*(t/CM_PER_HARTREE for t in tensors[1:]),G,G1,G2,scalar,'complete')
    inactive=[i for i in range(len(freq)) if i not in active]
    modal=TransitionStateField.from_trinity(field,barrier_energy_cm=.5*sum(freq[inactive]),basis_id=f'{chart}:{len(active)}D')
    nf=solve_transition_state_normal_form(modal)
    bath=np.zeros((1,len(active)-1),int)
    energies=np.array([transition_state_channel_matrix(nf,I,bath)[0,0].real for I in [-.4,0.,.4]])
    common=.5*sum(freq[1:])+np.array([-.15,0.,.15])*abs(freq[0])
    probabilities=[]
    for energy in common:
        try:probabilities.append(transition_state_transmission(nf,energy,bath,action_interval=(-.6,.6))['cumulative_probability'])
        except ValueError:probabilities.append(None)
    return dict(chart=chart,dimension=len(active),active_mode_indices=active,
        active_harmonic_frequencies_cm=freq[active].tolist(),
        fitted_frequencies_cm=modal.signed_frequencies_cm.tolist(),
        radius=radius,fit_max_residual_cm=residual,gradient_norm_cm=float(np.linalg.norm(tensors[0])),
        potential_cubic_norm_cm=float(np.linalg.norm(modal.cubic_cm)),
        kinetic_cubic_norm_cm=float(np.linalg.norm(modal.metric_first_cm)),
        potential_quartic_norm_cm=float(np.linalg.norm(modal.quartic_cm)),
        intrinsic_measure_scalar_cm=scalar,
        ground_channel_energy_at_actions_cm=energies.tolist(),actions=[-.4,0.,.4],
        common_probe_energies_cm=common.tolist(),ground_probabilities=probabilities,
        ground_shift_from_full_harmonic_bath_cm=float(energies[1]-.5*sum(freq[1:])),
        finite_ground_channel=True,full_molecular_rate_qualified=False)


def cases():
    data=json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']
    for name,key,surface in [('H_CH4','H_CH4','ch52008'),('D_CH4','H_CH4','ch52008'),('H_C2H6','H_C2H6','C2H6H-rev2019')]:
        xyz=np.array(data[key]['xyz_A'])
        masses=np.array([MASS_H,12.,MASS_H,MASS_H,MASS_H,MASS_H]) if len(xyz)==6 else np.array([12.,12.]+[MASS_H]*7)
        if name=='D_CH4':masses[-1]=2.01410177812
        yield name,surface,xyz,masses


def run():
    result=dict(scope='2D/4D frozen-bath intrinsic Eckart-slice models; no full-dimensional reference',
                machine='local laptop',full_molecular_rates_qualified=False,cases={})
    output=REPORT/'reduced_molecular_models.json'
    for name,surface,xyz,masses in cases():
        pes=Surface(surface);freq,vec=modes(pes,xyz,masses)
        if sum(freq<0)!=1:raise RuntimeError('index-one TS required')
        roots=np.repeat(np.sqrt(masses),3)
        L=vec/roots[:,None]*np.sqrt(KANG/abs(freq))[None,:]
        delta=.06*L[:,0]
        def modal_force(point):
            return gradient(lambda x:pes(x.reshape(xyz.shape)),point.ravel(),h=1e-4)@L*CM_KCAL
        arr=(modal_force(xyz+delta.reshape(xyz.shape))-2*modal_force(xyz)+modal_force(xyz-delta.reshape(xyz.shape)))/.06**2
        ranking=np.argsort(-abs(arr[1:]))+1
        item=dict(surface=surface,masses_amu=masses.tolist(),full_harmonic_frequencies_cm=freq.tolist(),
                  selection='stable modes ranked by absolute Cartesian C_arr, identical for both charts',
                  reaction_reaction_bath_cubic_cm=arr.tolist(),models=[],path_checks=[])
        result['cases'][name]=item
        for dim in [2,4]:
            active=[0]+ranking[:dim-1].tolist()
            for chart in ['cartesian','internal']:
                for radius in [.18,.24]:
                    row=solve_model(pes,xyz,masses,freq,vec,active,chart,radius)
                    item['models'].append(row);output.write_text(json.dumps(result,indent=2)+'\n')
                    print(name,dim,chart,radius,row['ground_shift_from_full_harmonic_bath_cm'],flush=True)
        # A short independent path checks whether the mode problem generalizes.
        for sign in [-1,1]:
            sol,descent=adaptive_irc(pes,xyz,masses,vec[:,0],sign,length=1.,max_step=.01)
            for arc in [.01,.26,.51,.76,1.01]:
                x=sol.sol(arc);point=(x/roots).reshape(xyz.shape)
                internal=valence_transverse_modes(pes,point,masses)
                cart,_=modes(pes,point,masses,descent(arc,x))
                item['path_checks'].append(dict(branch=sign,arc_A_sqrt_amu=arc,
                    internal_min_cm=float(min(internal['frequencies_cm'])),cartesian_min_cm=float(min(cart)),
                    internal_negative_modes=internal['negative_mode_count']))
        output.write_text(json.dumps(result,indent=2)+'\n')
        print('COMPLETE',name,flush=True)

if __name__=='__main__':run()
