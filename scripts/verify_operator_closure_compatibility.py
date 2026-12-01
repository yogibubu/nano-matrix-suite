"""Exact 2/3-state references and branch-compatibility diagnostic.

This is a verification reference, not a new HDC closure. Analytic roots and
polynomial projectors still solve a finite spectral problem. Production code
is not modified and no claim of occupation-polynomial closure is made.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.collective_contact import collective_contact_graph


def two_state(h):
    origin=float(np.trace(h).real/2)
    centered=h-origin*np.eye(2)
    radius=float(np.sqrt(np.trace(centered@centered).real/2))
    if radius==0:
        raise ValueError('individual projectors undefined at complete degeneracy')
    return np.array([origin-radius,origin+radius]),np.array([
        (np.eye(2)-centered/radius)/2,(np.eye(2)+centered/radius)/2])


def three_state(h):
    origin=float(np.trace(h).real/3)
    centered=h-origin*np.eye(3)
    scale=float(np.sqrt(np.trace(centered@centered).real/6))
    if scale==0:
        raise ValueError('individual projectors undefined at complete degeneracy')
    r=float(np.linalg.det(centered/scale).real/2)
    theta=np.arccos(np.clip(r,-1.,1.))/3
    roots=np.sort(origin+2*scale*np.cos(theta+2*np.pi*np.arange(3)/3))
    projectors=[]
    for i in range(3):
        other=[j for j in range(3) if j!=i]
        j,k=other
        value=((h-roots[j]*np.eye(3))@(h-roots[k]*np.eye(3))
               / ((roots[i]-roots[j])*(roots[i]-roots[k])))
        projectors.append((value+value.conj().T)/2)
    return roots,np.array(projectors)


def strengths(projectors,operator):
    return np.array([[np.trace(pb@operator@pa@operator.conj().T).real
        for pb in projectors] for pa in projectors])


def verify(h,operator,formula):
    roots,p=formula(h)
    exact,v=np.linalg.eigh(h)
    pref=np.array([np.outer(v[:,i],v[:,i].conj()) for i in range(len(h))])
    identity=np.eye(len(h))
    errors=dict(energy=float(np.max(abs(roots-exact))),
        projector=float(np.max([np.linalg.norm(x-y,2) for x,y in zip(p,pref)])),
        idempotency=float(max(np.linalg.norm(x@x-x,2) for x in p)),
        completeness=float(np.linalg.norm(sum(p)-identity,2)),
        strengths=float(np.max(abs(strengths(p,operator)-strengths(pref,operator)))))
    assert max(errors.values())<1e-10, errors
    return errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    maxima={key:0. for key in ['energy','projector','idempotency','completeness','strengths']}
    for dimension,formula in [(2,two_state),(3,three_state)]:
        operator=np.diag(np.arange(1,dimension+1.))
        operator[0,1]=operator[1,0]=.3
        for t in np.linspace(-4.,4.,201):
            if dimension==2:
                h=np.array([[-t,.4+.1j],[.4-.1j,t]],complex)
            else:
                h=np.array([[-t,.4,.23*np.exp(.37j)],
                    [.4,t,.31],[.23*np.exp(-.37j),.31,1.2+.15*t]],complex)
            errors=verify(h,operator,formula)
            for key in maxima:
                maxima[key]=max(maxima[key],errors[key])
    # Locate the branch obstruction in the rejected smooth interpolation.
    def difference(d):
        _,p=two_state(np.array([[0.,1.],[1.,d]]))
        c=collective_contact_graph([[0]],[[d]],[[1]]).unitary[:,:1]
        state=c@c.conj().T
        return float(np.trace((p[0]-p[1])@state).real)
    crossing=float(brentq(difference,-8.,8.,xtol=1e-13))
    _,p=two_state(np.array([[0.,1.],[1.,crossing]]))
    c=collective_contact_graph([[0]],[[crossing]],[[1]]).unitary[:,:1]
    fidelities=[float(np.trace(pi@c@c.conj().T).real) for pi in p]
    assert max(abs(np.array(fidelities)-.5))<1e-11
    # Shared intermediate state: no direct 0↔2 coupling is present.
    weak=[]
    v=np.array([[0.,.4,0.],[.4,0.,.3],[0.,.3,0.]])
    for lam in [.04,.02,.01]:
        h=np.diag([0.,2.,5.])+lam*v
        _,p=three_state(h)
        weak.append(dict(scale=lam,projector_20=float(p[0,2,0].real),
            divided_by_scale_squared=float(p[0,2,0].real/lam**2)))
    predicted=.4*.3/(2.*5.)
    assert abs(weak[-1]['divided_by_scale_squared']-predicted)<1e-6
    report=dict(schema='matrix.trinity.operator_closure_compatibility.v1',
        interpretation='exact small-system verification references, not an HDCPT2 closure',
        numpy=np.__version__,python=platform.python_version(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reference_comparisons=402,maximum_errors=maxima,
        fixed_bare_label_obstruction=dict(gap_over_coupling=crossing,
            fidelities_to_both_exact_states=fidelities,
            interpretation='equal-overlap branch crossing is unavoidable for a continuous fixed bare label on both wings'),
        shared_path=dict(harmonic_energies=[0.,2.,5.],coupling_01=.4,coupling_12=.3,
            direct_coupling_02=0.,predicted_second_order_coefficient=predicted,results=weak),
        new_hdc_closure_derived=False,production_change=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
