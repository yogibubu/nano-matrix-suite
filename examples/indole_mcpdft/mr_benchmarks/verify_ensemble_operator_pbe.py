"""Physical finite-Fock-space tests of the fragment-free ensemble operator model.

Exact small-space RDMs and a discrete zero-gradient translated-PBE quadrature
are used for invariance/separability tests, not molecular accuracy claims.
Only Mac Studio may execute this numerical cascade.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import dft,fci,lib
from fit_static_occupation_law import read,sha
import ensemble_operator_pbe as model


def determinants(k,n):
    return [sum(1<<p for p in occupied) for occupied in combinations(range(k),n)]


def remove(bit,p):
    if not bit & (1<<p):return None
    return bit^(1<<p),(-1)**((bit&((1<<p)-1)).bit_count())


def rdms(vector,k,n):
    basis=determinants(k,n);assert len(vector)==len(basis)
    np.testing.assert_allclose(np.vdot(vector,vector),1,rtol=0,atol=1e-12)
    prev={b:i for i,b in enumerate(determinants(k,n-1))};two={b:i for i,b in enumerate(determinants(k,n-2))}
    one=np.zeros((k,len(prev)),complex);pair=np.zeros((k*k,len(two)),complex)
    for bit,c in zip(basis,vector):
        for i in range(k):
            a=remove(bit,i)
            if a is None:continue
            one[i,prev[a[0]]]+=a[1]*c
            for j in range(k):
                b=remove(a[0],j)
                if b is not None:pair[i*k+j,two[b[0]]]+=a[1]*b[1]*c
    gamma=one@one.conj().T;gamma2=pair@pair.conj().T
    np.testing.assert_allclose(np.trace(gamma),n,rtol=0,atol=1e-12)
    np.testing.assert_allclose(np.einsum('ijkj->ik',gamma2.reshape(k,k,k,k)),(n-1)*gamma,rtol=0,atol=1e-12)
    return gamma,gamma2


def mixture(vectors,weights,m,n):
    pairs=[rdms(v,2*m,n) for v in vectors]
    return sum(w*p[0] for w,p in zip(weights,pairs)),sum(w*p[1] for w,p in zip(weights,pairs))


def slater(occupied):
    k,n=occupied.shape
    return np.array([np.linalg.det(occupied[list(c),:]) for c in combinations(range(k),n)])


def product(a,b,ma,mb,na,nb):
    m=ma+mb;full=determinants(2*m,na+nb);index={bit:i for i,bit in enumerate(full)};v=np.zeros(len(full),complex)
    for ba,ca in zip(determinants(2*ma,na),a):
        oa=[p for p in range(2*ma) if ba&(1<<p)]
        mapped_a=[p if p<ma else m+p-ma for p in oa]
        for bb,cb in zip(determinants(2*mb,nb),b):
            ob=[p for p in range(2*mb) if bb&(1<<p)]
            mapped_b=[ma+p if p<mb else m+ma+p-mb for p in ob]
            ordered=mapped_a+mapped_b;inversions=sum(x>y for i,x in enumerate(ordered) for y in ordered[i+1:])
            v[index[sum(1<<p for p in ordered)]]+=(-1)**inversions*ca*cb
    return v


def parent_and_energy(gamma,gamma2,h,u,phi=None):
    m=h.shape[0];k=2*m;phi=np.eye(m) if phi is None else phi
    pair_v=np.diag([u[i%m,j%m] for i in range(k) for j in range(k)])
    # This routine uses the site interaction. Orbital covariance is independently
    # checked by transporting the full interaction matrix and parent potentials.
    spin_h=np.kron(np.eye(2),h);r=model.spin_trace(gamma)
    n=np.diag(phi@r@phi.conj().T).real
    pi=np.zeros(m)
    for g,row in enumerate(phi):
        for s in range(2):
            for t in range(2):
                a=np.zeros(k,complex);b=np.zeros(k,complex);a[s*m:(s+1)*m]=row;b[t*m:(t+1)*m]=row
                v=np.kron(a,b);pi[g]+=.5*(v@gamma2@v.conj()).real
    ratio=np.divide(4*pi,n*n,out=np.ones_like(n),where=n>0)
    z=np.sqrt(np.maximum(0,1-ratio));rho=np.zeros((2,4,m));rho[0,0]=n*(1+z)/2;rho[1,0]=n*(1-z)/2
    empty=np.zeros_like(rho[0])
    ex_density=n*dft.libxc.eval_xc('GGA_X_PBE',rho,spin=1,deriv=0)[0]
    ec_density=n*dft.libxc.eval_xc('GGA_C_PBE',rho,spin=1,deriv=0)[0]
    ss=(rho[0,0]*dft.libxc.eval_xc('GGA_C_PBE',(rho[0],empty),spin=1,deriv=0)[0]
        +rho[1,0]*dft.libxc.eval_xc('GGA_C_PBE',(empty,rho[1]),spin=1,deriv=0)[0])
    os=ec_density-ss
    mss=phi.conj().T@np.diag(np.divide(ss,n,out=np.zeros_like(n),where=n>0))@phi
    mos=phi.conj().T@np.diag(np.divide(os,n,out=np.zeros_like(n),where=n>0))@phi
    cs=model.parent_energy_matrix(r,mss);co=model.parent_energy_matrix(r,mos)
    np.testing.assert_allclose(np.trace(cs+co).real,ec_density.sum(),rtol=0,atol=1e-12)
    j=.5*float(np.diag(r).real@u@np.diag(r).real)
    x=-.5*sum(u[i%m,jj%m]*abs(gamma[i,jj])**2 for i in range(k) for jj in range(k))
    classical=float(np.trace(spin_h@gamma).real)+j
    result=model.energy(gamma,gamma2,pair_v,classical,x,float(ex_density.sum()),float(ec_density.sum()),cs,co)
    return result,dict(gamma=gamma,pair_density=gamma2,pair_interaction=pair_v,classical=classical,exchange_gamma=x,
                       exchange_parent=float(ex_density.sum()),correlation_parent=float(ec_density.sum()),c_same=cs,c_opposite=co),mss,mos


def main():
    p=argparse.ArgumentParser();p.add_argument('indole',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(20261223);checks=[]
    m,n=3,2;dim=len(determinants(2*m,n))
    q,_=np.linalg.qr(rng.normal(size=(dim,dim))+1j*rng.normal(size=(dim,dim)))
    vectors=[q[:,i] for i in range(3)];weights=np.full(3,1/3)
    gamma,pair=mixture(vectors,weights,m,n);h=np.diag([-1.,-.7,-.3]);u=np.array([[1.,.2,.1],[.2,.8,.15],[.1,.15,.6]])
    value,inputs,mss,mos=parent_and_energy(gamma,pair,h,u)
    transform,_=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
    rotated=[sum(vectors[j]*transform[j,i] for j in range(3)) for i in range(3)]
    g2,p2=mixture(rotated,weights,m,n);new,_,_,_=parent_and_energy(g2,p2,h,u)
    e_error=abs(new['energy_hartree']-value['energy_hartree']);assert e_error<1e-10
    checks.append(dict(check='Active unitary redefinition of equal-weight ensemble states',energy_error_hartree=e_error,RDM_error=float(max(np.max(abs(gamma-g2)),np.max(abs(pair-p2))))))
    # Unequal physical weights: transform their matrix with the state basis.
    w=np.array([.6,.3,.1]);gw,pw=mixture(vectors,w,m,n);ew,_,_,_=parent_and_energy(gw,pw,h,u)
    wm=transform.conj().T@np.diag(w)@transform;wv,wu=np.linalg.eigh(wm)
    decomposed=[sum(rotated[j]*wu[j,i] for j in range(3)) for i in range(3)]
    gr,pr=mixture(decomposed,wv,m,n);er,_,_,_=parent_and_energy(gr,pr,h,u)
    error=abs(ew['energy_hartree']-er['energy_hartree']);assert error<1e-10
    checks.append(dict(check='Unequal-weight ensemble representation covariance',energy_error_hartree=error))
    # Passive spatial-orbital representation change, including nonlocal parent matrices.
    orb,_=np.linalg.qr(rng.normal(size=(m,m))+1j*rng.normal(size=(m,m)));spinorb=np.kron(np.eye(2),orb);two=np.kron(spinorb,spinorb)
    transformed=dict(inputs,gamma=spinorb.conj().T@gamma@spinorb,pair_density=two.conj().T@pair@two,
                     pair_interaction=two.conj().T@inputs['pair_interaction']@two,
                     c_same=orb.conj().T@inputs['c_same']@orb,c_opposite=orb.conj().T@inputs['c_opposite']@orb)
    new=model.energy(**transformed);error=abs(new['energy_hartree']-value['energy_hartree']);assert error<1e-10
    checks.append(dict(check='Spatial orbital unitary covariance',energy_error_hartree=error))
    # Physical global spin rotation: translated parent n and on-top pair density are scalar.
    spin,_=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)));rot=np.kron(spin,np.eye(m));rot2=np.kron(rot,rot)
    gs=rot.conj().T@gamma@rot;ps=rot2.conj().T@pair@rot2
    new,_,_,_=parent_and_energy(gs,ps,h,u);error=abs(new['energy_hartree']-value['energy_hartree']);assert error<1e-10
    checks.append(dict(check='Global SU(2) covariance of energy',energy_error_hartree=error))
    # Single Slater determinant in arbitrary spinor orbitals, not only a closed-shell site determinant.
    spinors,_=np.linalg.qr(rng.normal(size=(2*m,2*m))+1j*rng.normal(size=(2*m,2*m)))
    det=slater(spinors[:,:n]);gd,pd=rdms(det,2*m,n);res,ins,_,_=parent_and_energy(gd,pd,h,u)
    target=ins['classical']+.2*ins['exchange_gamma']+.8*ins['exchange_parent']+ins['correlation_parent']
    error=abs(res['energy_hartree']-target);assert error<1e-10
    checks.append(dict(check='Determinant H20 full-PBE-correlation limit',energy_error_hartree=error,max_chi=float(max(res['operator']['chi_spectrum']))))
    # Heterogeneous fragments with different electron filling: actual Fock-space products.
    product_checks=[]
    for ma,mb,na,nb in [(2,3,2,2),(2,3,2,4),(2,2,2,2)]:
        av=rng.normal(size=len(determinants(2*ma,na)))+1j*rng.normal(size=len(determinants(2*ma,na)));av/=np.linalg.norm(av)
        bv=rng.normal(size=len(determinants(2*mb,nb)))+1j*rng.normal(size=len(determinants(2*mb,nb)));bv/=np.linalg.norm(bv)
        ga,pa=rdms(av,2*ma,na);gb,pb=rdms(bv,2*mb,nb)
        ha=np.diag(-np.linspace(.7,1.,ma));hb=np.diag(-np.linspace(.3,.8,mb))
        ua=np.diag(np.linspace(.6,1.,ma))+np.ones((ma,ma))*.1;ub=np.diag(np.linspace(.5,.8,mb))+np.ones((mb,mb))*.15
        ea,_,_,_=parent_and_energy(ga,pa,ha,ua);eb,_,_,_=parent_and_energy(gb,pb,hb,ub)
        whole=product(av,bv,ma,mb,na,nb);gg,pp=rdms(whole,2*(ma+mb),na+nb)
        hh=np.zeros((ma+mb,ma+mb));uu=hh.copy();hh[:ma,:ma]=ha;hh[ma:,ma:]=hb;uu[:ma,:ma]=ua;uu[ma:,ma:]=ub
        full,_,_,_=parent_and_energy(gg,pp,hh,uu);error=abs(full['energy_hartree']-ea['energy_hartree']-eb['energy_hartree']);assert error<1e-10
        product_checks.append(dict(fragment_spaces=[[na,ma],[nb,mb]],energy_error_hartree=error,reference_fragment_counterterm_used=False))
    # Adding an empty orthogonal orbital must not dilute any mixing operator.
    original=vectors[0];expanded=np.zeros(len(determinants(8,n)),complex);lookup={b:i for i,b in enumerate(determinants(8,n))}
    for bit,c in zip(determinants(6,n),original):
        new_bit=sum(1<<(p if p<3 else p+1) for p in range(6) if bit&(1<<p))
        expanded[lookup[new_bit]]=c
    ge,pe=rdms(expanded,8,n);he=np.zeros((4,4));ue=he.copy();he[:3,:3]=h;he[3,3]=1.;ue[:3,:3]=u;ue[3,3]=.8
    expanded_value,_,_,_=parent_and_energy(ge,pe,he,ue)
    go,po=rdms(original,6,n);original_value,_,_,_=parent_and_energy(go,po,h,u)
    error=abs(expanded_value['energy_hartree']-original_value['energy_hartree']);assert error<1e-10
    checks.append(dict(check='Empty spectator orbital extension',energy_error_hartree=error))
    # Frechet derivative is stable in a degenerate eigenspace and across capped/uncapped subspaces.
    gg=np.diag([.1,.1,.4,.7]);direction=rng.normal(size=(4,4));direction=(direction+direction.T)/2
    analytic=model.spectral_frechet(gg,direction)
    def spectral(x):
        ev,uv=np.linalg.eigh(x);return (uv*np.minimum(1.,(ev/.67)**6))@uv.conj().T
    step=1e-6;numeric=(spectral(gg+step*direction)-spectral(gg-step*direction))/(2*step)
    derivative_error=float(np.max(abs(numeric-analytic)));assert derivative_error<1e-8
    # Current molecular operator: no molecular energy or excited-state assignment is inferred.
    wave=args.indole/'mc25_basis_active/junccpvtz/wavefunction.npz';data=np.load(wave)
    dm=np.mean([np.asarray(fci.direct_spin1.make_rdm1s(ci,9,(5,5))) for ci in data['ci']],axis=0)
    molecular=np.zeros((18,18));molecular[:9,:9]=dm[0];molecular[9:,9:]=dm[1]
    op=model.shared_operator(molecular)
    output=dict(status='PASS',request=dict(driver_sha256=sha(Path(__file__)),owner_sha256=sha(Path(model.__file__)),indole_wavefunction_sha256=sha(wave),
                                         scale=.67,power=6,pair_reference_orbitals=3,parameter_fitting=False,electronic_optimization=False),
                host=platform.node(),finite_Fock_space_checks=checks,fragment_free_product_checks=product_checks,
                spectral_Frechet_error=derivative_error,
                indole_operator=dict(G_spectrum=op['G_spectrum'].tolist(),chi_spectrum=op['chi_spectrum'].tolist(),B_spectrum=op['B_spectrum'].tolist()),
                qualification='A general ensemble-RDM energy construction verified in finite orthonormal spaces. Discrete translated-PBE quadrature is a structural fixture, not a molecular benchmark. No optimized electronic spectrum, variational molecular solver, exact AC closure, pair-hole representability or spin-multiplet accuracy claim.')
    (args.output/'validation.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
