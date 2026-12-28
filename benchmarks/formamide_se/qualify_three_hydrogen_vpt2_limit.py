"""Independent LOCK Galerkin check of the reduced VPT2 weak-coupling limit.

Analytic harmonic product functions span all ground-state transitions induced
by a linear vibration/rotation metric. Shrinking only the rotation-coupling
jet separates its leading second-order coefficient from higher orders.
"""
from itertools import product
import os
import json
import numpy as np
from scipy.special import eval_hermite, factorial
from fit_three_hydrogen_surface import BASE, save
from matrix_dvr.coordinate_grids import confined_dvr_grid
from matrix_dvr.lam_metric import lam_rotation_surface_from_metric_tensors
from matrix_rovib.lam_rotation import LAMBasis, LAMRotationWorkspace, _lam_contraction_digest
from matrix_rovib.lam_rotational_observables import lam_rotational_observables

CM=29979.2458
KINETIC=2*505379.0090099937/CM


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical qualification only')
    counterroot=BASE/os.environ.get('FAM_COUNTERTERM_OUT','matched_counterterms_3D')
    out=BASE/os.environ.get('FAM_QUALIFICATION_OUT','mapped_isotopes')
    data=np.load(counterroot/'parent_tensors.npz')
    g0,g1,g2,w=(data[k] for k in ('g0','g1','g2','w'))
    expected=np.array(json.loads((counterroot/'results.json').read_text())['parent']['model_VPT2_MHz'])
    states=sorted(product(range(3),repeat=3),key=lambda n:np.dot(w,n))
    rows=[]
    for size in (31,45,61):
        axes=(confined_dvr_grid(-5.5,5.5,size),)*3
        mesh=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1)
        q=mesh.reshape(-1,3);shape=(size,)*3;step=axes[0][1]-axes[0][0]
        functions=np.stack([eval_hermite(n,axes[0])*np.exp(-axes[0]**2/2)/np.sqrt(2**n*factorial(n)*np.sqrt(np.pi))*np.sqrt(step) for n in range(3)])
        vectors=np.column_stack([np.einsum('i,j,k->ijk',functions[n[0]],functions[n[1]],functions[n[2]]).ravel() for n in states])
        vectors=np.linalg.qr(vectors,mode='reduced')[0].astype(complex)
        basis=LAMBasis(np.array([np.dot(w,np.array(n)+.5)*CM for n in states]),vectors,(),None,
            'analytic_harmonic_product_Galerkin',primitive_size=len(q))
        values=[]
        for coupling in (.05,.025):
            contra=np.broadcast_to(g0,(len(q),6,6)).copy()
            cross=coupling*np.einsum('abk,nk->nab',g1[:3,3:,:],q)
            contra[:,:3,3:]=cross;contra[:,3:,:3]=cross.swapaxes(-1,-2)
            contra[:,3:,3:]+=.5*coupling**2*np.einsum('abk,nk->nab',g2[3:,3:,:],q*q)
            # The Taylor model is a symmetric metric; remove only roundoff in
            # finite-difference jets before its algebraic inversion.
            if np.max(abs(contra-contra.swapaxes(-1,-2)))>1e-7:
                raise ValueError('Nonsymmetric counterterm metric jet')
            contra=.5*(contra+contra.swapaxes(-1,-2))
            cov=KINETIC*np.linalg.inv(contra)
            cov=.5*(cov+cov.swapaxes(-1,-2))
            surface=lam_rotation_surface_from_metric_tensors(axes,
                (.5*np.einsum('i,ni->n',w,q*q)*CM).reshape(shape),
                cov[:,3:,3:].reshape(shape+(3,3)),cov[:,3:,:3].reshape(shape+(3,3)),
                cov[:,:3,:3].reshape(shape+(3,3)),periodic=(False,)*3)
            workspace=LAMRotationWorkspace(basis,{},None,_lam_contraction_digest(surface),None,
                len(states),True,'dvr',None)
            obs=lam_rotational_observables(surface,dict(variables=[],lam_states=len(states)),workspace=workspace)
            delta=(np.array(obs['constants_MHz'])-np.linalg.eigvalsh(g0[3:,3:]*CM/2)[::-1])/coupling**2
            values.append(delta)
        zero_limit=(4*values[1]-values[0])/3
        rows.append(dict(grid=size,spacing=float(step),scaled_delta_variants_MHz=[v.tolist() for v in values],
            zero_coupling_limit_MHz=zero_limit.tolist()))
        save(out/'vpt2_limit_progress.json',dict(variants=rows))
    x=np.array([r['spacing']**2 for r in rows]);y=np.array([r['zero_coupling_limit_MHz'] for r in rows])
    limits=np.linalg.solve(np.column_stack([np.ones(3),x,x*x]),y)[0]
    error=float(max(abs(limits-expected)))
    report=dict(passed=bool(error<.1),expected_counterterm_MHz=expected.tolist(),
        LOCK_zero_coupling_and_h4_grid_limit_MHz=limits.tolist(),maximum_error_MHz=error,
        threshold_MHz=.1,variants=rows,new_QM_jobs=0,
        scope='Independent canonical LOCK operator contraction in an analytic harmonic-product Galerkin basis; no PES coefficients fitted to MW observations')
    save(out/'vpt2_limit_qualification.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
