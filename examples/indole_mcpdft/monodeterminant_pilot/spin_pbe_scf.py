"""Experimental collinear PBE spin-correlation weights for ground-state SCF.

Stoll convention: C_ss = C_PBE[n_alpha,0] + C_PBE[0,n_beta].
Physical spin-resolved AC correlation is not inferred from that convention.
Only energies and first GGA derivatives are implemented and qualified here.
"""
import numpy as np
from pyscf.dft import libxc


def make_eval_xc(hf_exchange, parallel=1., antiparallel=1.):
    def evaluate(xc_code, rho, spin=0, relativity=0, deriv=1, omega=None, verbose=None):
        if deriv not in (0, 1):
            raise NotImplementedError('This experimental SCF functional has no qualified fxc/kxc.')
        if spin not in (0, 1):
            raise ValueError('Only collinear unpolarized/polarized GGA input is supported.')
        original = np.asarray(rho)
        densities = np.stack([original/2, original/2]) if spin==0 else original
        x = libxc.eval_xc('GGA_X_PBE', densities, spin=1, deriv=deriv)
        c = libxc.eval_xc('GGA_C_PBE', densities, spin=1, deriv=deriv)
        total_density = densities[:,0].sum(axis=0)
        exc = (1-hf_exchange)*x[0]+antiparallel*c[0]
        vrho = vsigma = None
        if deriv:
            vrho = (1-hf_exchange)*x[1][0]+antiparallel*c[1][0]
            vsigma = (1-hf_exchange)*x[1][1]+antiparallel*c[1][1]
        difference = parallel-antiparallel
        if difference:
            empty = np.zeros_like(densities[0])
            ca = libxc.eval_xc('GGA_C_PBE', (densities[0],empty), spin=1, deriv=deriv)
            cb = libxc.eval_xc('GGA_C_PBE', (empty,densities[1]), spin=1, deriv=deriv)
            energy_density = densities[0,0]*ca[0]+densities[1,0]*cb[0]
            exc += difference*np.divide(energy_density,total_density,
                                       out=np.zeros_like(total_density),where=total_density>1e-30)
            if deriv:
                vrho[:,0] += difference*ca[1][0][:,0]
                vrho[:,1] += difference*cb[1][0][:,1]
                vsigma[:,0] += difference*ca[1][1][:,0]
                vsigma[:,2] += difference*cb[1][1][:,2]
        if deriv and spin==0:
            vrho = vrho.sum(axis=1)/2
            vsigma = vsigma.sum(axis=1)/4
        return exc, (vrho,vsigma,None,None) if deriv else None, None, None
    return evaluate


def verify_derivatives():
    rng = np.random.default_rng(20261223)
    max_native_error = max_fd_error = 0.
    custom = make_eval_xc(.2,.8,1.)
    for spin in [0,1]:
        rho = np.empty((4,5)) if spin==0 else np.empty((2,4,5))
        if spin==0:
            rho[0] = rng.uniform(.03,.4,5)
            rho[1:] = rng.normal(0,.01,(3,5))
        else:
            rho[:,0] = rng.uniform(.03,.3,(2,5))
            rho[:,1:] = rng.normal(0,.01,(2,3,5))
        for a, code in [(.25,'PBE0'),(.2,'0.2*HF+0.8*GGA_X_PBE,GGA_C_PBE')]:
            ours = make_eval_xc(a,1.,1.)('',rho,spin=spin)
            native = libxc.eval_xc(code,rho,spin=spin,deriv=1)
            for left,right in [(ours[0],native[0]),(ours[1][0],native[1][0]),(ours[1][1],native[1][1])]:
                max_native_error = max(max_native_error,float(np.max(abs(left-right))))
                np.testing.assert_allclose(left,right,rtol=0,atol=1e-12)
        exc,vxc,_,_ = custom('',rho,spin=spin)
        if spin==0:
            gradient = np.vstack([vxc[0],2*vxc[1]*rho[1:]])
        else:
            gradient = np.empty_like(rho)
            gradient[:,0] = vxc[0].T
            gradient[0,1:] = 2*vxc[1][:,0]*rho[0,1:]+vxc[1][:,1]*rho[1,1:]
            gradient[1,1:] = 2*vxc[1][:,2]*rho[1,1:]+vxc[1][:,1]*rho[0,1:]
        for index in np.ndindex(rho.shape[:-1]):
            step = 1e-6
            plus,minus = rho.copy(),rho.copy()
            plus[index] += step
            minus[index] -= step
            def energy_density(array):
                density = array[0] if spin==0 else array[:,0].sum(axis=0)
                return density*custom('',array,spin=spin,deriv=0)[0]
            numerical = (energy_density(plus)-energy_density(minus))/(2*step)
            error = float(np.max(abs(numerical-gradient[index])))
            max_fd_error = max(max_fd_error,error)
            np.testing.assert_allclose(numerical,gradient[index],rtol=0,atol=2e-7)
        if spin:
            swapped = custom('',rho[::-1],spin=1)
            np.testing.assert_allclose(swapped[0],exc,rtol=0,atol=1e-12)
            np.testing.assert_allclose(swapped[1][0],vxc[0][:,::-1],rtol=0,atol=1e-12)
            np.testing.assert_allclose(swapped[1][1],vxc[1][:,[2,1,0]],rtol=0,atol=1e-12)
    return dict(native_PBE0_and_PBE20_semilocal_equivalence_error=max_native_error,
                finite_difference_first_derivative_error=max_fd_error,
                checks='RKS and UKS GGA chain rule; native PBE0/PBE20 equivalence; alpha/beta interchange; 80/100 parallel/opposite first derivatives',
                limitation='Only ground-state SCF energy/vxc. No second derivatives, response, gradients or spin-resolved exact AC claim.')
