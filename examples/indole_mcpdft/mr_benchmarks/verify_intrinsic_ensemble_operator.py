"""Physical Fock-space checks of statistical-mixture rejection and derivatives.

Run only on the verified Mac Studio. No parameters or tolerances are fitted.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import numpy as np
from pyscf import fci,lib
from fit_static_occupation_law import sha
from verify_ensemble_operator_pbe import determinants,remove,rdms,slater,product
import intrinsic_ensemble_operator_pbe as model


def transitions(vectors,k,n):
    lower={b:i for i,b in enumerate(determinants(k,n-1))}
    ann=np.zeros((len(vectors),k,len(lower)),complex)
    for i,vector in enumerate(vectors):
        for bit,c in zip(determinants(k,n),vector):
            for p in range(k):
                a=remove(bit,p)
                if a is not None:ann[i,p,lower[a[0]]]+=a[1]*c
    return np.array([[ann[j]@ann[i].conj().T for j in range(len(vectors))] for i in range(len(vectors))])


def main():
    p=argparse.ArgumentParser();p.add_argument('indole',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261223);checks=[];k=6;n=2;dim=len(determinants(k,n))
    basis=np.eye(dim,dtype=complex);all_d=transitions(basis,k,n)
    def check(label,error,tol=1e-10):
        assert error<tol,(label,error)
        checks.append(dict(check=label,max_error=float(error),tolerance=tol))
    # Pure states: exact occupation nonidempotency, including complex states.
    pure_error=0.
    for _ in range(10):
        v=rng.normal(size=dim)+1j*rng.normal(size=dim);v/=np.linalg.norm(v)
        d=transitions([v],k,n);op=model.intrinsic_operator(np.ones((1,1)),d)
        gamma=rdms(v,k,n)[0]
        pure_error=max(pure_error,np.max(abs(op['Q']-(gamma-gamma@gamma))))
    check('Pure-state occupation limit',pure_error)
    # Arbitrary NONORTHOGONAL determinants: stronger than a diagonal site mixture.
    rejection=0.;classical_gamma_nonidempotency=[]
    for _ in range(20):
        vectors=[]
        for j in range(4):
            orbitals,_=np.linalg.qr(rng.normal(size=(k,k))+1j*rng.normal(size=(k,k)))
            vectors.append(slater(orbitals[:,:n]))
        weights=rng.random(4);weights/=weights.sum()
        rho=sum(w*np.outer(v,v.conj()) for w,v in zip(weights,vectors))
        op=model.intrinsic_operator(rho,all_d)
        rejection=max(rejection,float(np.max(op['chi_spectrum'])))
        classical_gamma_nonidempotency.append(float(np.trace(op['gamma']-op['gamma']@op['gamma']).real))
    check('Nonorthogonal Slater-mixture adaptive operator is zero',rejection)
    # Representation invariance at equal AND unequal weights.
    states,_=np.linalg.qr(rng.normal(size=(dim,3))+1j*rng.normal(size=(dim,3)))
    vectors=[states[:,i] for i in range(3)];d=transitions(vectors,k,n)
    u,_=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
    dr=np.einsum('ia,jb,ijpq->abpq',u.conj(),u,d)
    for values in [[1/3]*3,[.6,.3,.1]]:
        w=np.diag(values);op=model.intrinsic_operator(w,d)
        rot=model.intrinsic_operator(u.conj().T@w@u,dr)
        check('State representation covariance '+str(values),np.max(abs(op['G']-rot['G'])))
    # Spatial and global-spin covariance.
    orb,_=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
    w=np.diag([.6,.3,.1]);op=model.intrinsic_operator(w,d)
    transform=np.kron(np.eye(2),orb);dr=np.einsum('pa,ijpq,qb->ijab',transform.conj(),d,transform)
    rot=model.intrinsic_operator(w,dr)
    check('Orbital covariance',np.max(abs(rot['G']-orb.conj().T@op['G']@orb)))
    spin,_=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))
    transform=np.kron(spin,np.eye(3));dr=np.einsum('pa,ijpq,qb->ijab',transform.conj(),d,transform)
    rot=model.intrinsic_operator(w,dr);check('Global spin covariance',np.max(abs(rot['G']-op['G'])))
    # Product of mixed correlated fixed-charge ensembles: actual full Fock states.
    product_checks=[]
    for ma,mb,na,nb in [(2,3,2,2),(2,3,2,4)]:
        a,_=np.linalg.qr(rng.normal(size=(len(determinants(2*ma,na)),2))+1j*rng.normal(size=(len(determinants(2*ma,na)),2)))
        b,_=np.linalg.qr(rng.normal(size=(len(determinants(2*mb,nb)),2))+1j*rng.normal(size=(len(determinants(2*mb,nb)),2)))
        av=[a[:,i] for i in range(2)];bv=[b[:,i] for i in range(2)]
        wa=np.diag([.7,.3]);wb=np.diag([.55,.45])
        oa=model.intrinsic_operator(wa,transitions(av,2*ma,na));ob=model.intrinsic_operator(wb,transitions(bv,2*mb,nb))
        whole=[product(x,y,ma,mb,na,nb) for x in av for y in bv]
        full=model.intrinsic_operator(np.kron(wa,wb),transitions(whole,2*(ma+mb),na+nb))
        expected=np.zeros((ma+mb,ma+mb),complex);expected[:ma,:ma]=oa['G'];expected[ma:,ma:]=ob['G']
        error=np.max(abs(full['G']-expected));check('Mixed fixed-charge product direct sum '+str([na,ma,nb,mb]),error)
        product_checks.append(float(error))
    # W derivative, including sqrt(W), positive part and spectral exponent.
    direction=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3));direction=(direction+direction.conj().T)/2
    direction-=np.trace(direction)*np.eye(3)/3;direction/=np.linalg.norm(direction)
    h=1e-5;analytic=model.operator_derivative(w,d,direction)
    plus=model.intrinsic_operator(w+h*direction,d);minus=model.intrinsic_operator(w-h*direction,d)
    check('Full intrinsic-operator derivative',np.max(abs((plus['chi']-minus['chi'])/(2*h)-analytic['chi'])),1e-7)
    # Qualified saved molecular reference, with all transition 1-RDMs retained.
    wave=args.indole/'mc25_basis_active/junccpvtz/wavefunction.npz';data=np.load(wave);ci=list(data['ci'])
    molecular=np.zeros((3,3,18,18),complex)
    for i in range(3):
        for j in range(3):
            one=fci.direct_spin1.trans_rdm1s(ci[i],ci[j],9,(5,5))
            molecular[i,j,:9,:9]=one[0];molecular[i,j,9:,9:]=one[1]
    indole=model.intrinsic_operator(np.eye(3)/3,molecular)
    result=dict(status='PASS',host=platform.node(),request=dict(driver_sha256=sha(Path(__file__)),owner_sha256=sha(Path(model.__file__)),
                wavefunction_sha256=sha(wave),scale=.67,power=6,parameter_fitting=False),checks=checks,
                Slater_mixture_mean_gamma_nonidempotency_range=[min(classical_gamma_nonidempotency),max(classical_gamma_nonidempotency)],
                indole={key:indole[key].tolist() for key in ['Q_spectrum','G_spectrum','chi_spectrum','B_spectrum']})
    np.savez_compressed(args.output/'indole_transitions.npz',transitions=molecular)
    (args.output/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
