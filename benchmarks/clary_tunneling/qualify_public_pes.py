"""Local stationary-point and finite-difference checks of unmodified POTLIB PESs.

No electronic structure calculations. Does not qualify thermal rates or SCT.
"""
from pathlib import Path
import ctypes
import json
import subprocess
import sys
import numpy as np
from scipy.optimize import root, minimize_scalar, minimize

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).with_name('public_pes')
BUILD = ROOT/'tmp/pdfs/clary_benchmarks/public_pes_build'
REPORT = ROOT/'docs/reports/clary_applications_20261024'
EH_KCAL = 627.5094740631
BOHR_ANG = .529177210903
MASS_H = 1.00782503223

WRAPPER = '''subroutine energy(n,x,e) bind(C,name="matrix_pes_energy")
use iso_c_binding
implicit none
integer(c_int), value :: n
real(c_double), intent(in) :: x(n,3)
real(c_double), intent(out) :: e
real(c_double) :: cart(25,3),anuzero,pengygs,pengyes(5),pengyij(15)
real(c_double) :: dgscart(25,3),descart(25,3,5),dijcart(25,3,15)
integer :: nulbl(25),nflag(20),nasurf(6,6),nder
logical, save :: first=.true.
common /usricm/ cart,anuzero,nulbl,nflag,nasurf,nder
common /usrocm/ pengygs,pengyes,pengyij,dgscart,descart,dijcart
if(first) then
 nflag(1)=2
 nflag(2)=1
 nder=0
 call prepot
 first=.false.
endif
cart=0d0
cart(1:n,:)=x
call pot
e=pengygs
end subroutine
'''


def gfortran_legacy_argument_flags():
    """Use the already established GCC-version guard for legacy sources."""
    version = subprocess.check_output(['gfortran', '-dumpversion'], text=True).strip()
    return ['-fallow-argument-mismatch'] if int(version.split('.')[0]) >= 10 else []


def fortran_library_link_flags():
    """Preserve native library linkage on Darwin and ELF compute hosts."""
    return ['-dynamiclib' if sys.platform == 'darwin' else '-shared', '-fPIC']


class Surface:
    def __init__(self, name):
        BUILD.mkdir(parents=True, exist_ok=True)
        wrapper = BUILD/'potlib_wrapper.f90'
        code = WRAPPER
        if name == 'C2H6H-rev2019':
            # This archived routine reads VENUS qpdot directly; CARTOU is commented out.
            code = code.replace('logical, save :: first=.true.',
                'real(c_double) :: q(27),pdot(27)\ninteger :: i,j\n'
                'common /qpdot/ q,pdot\nlogical, save :: first=.true.')
            code = code.replace('call pot\ne=pengygs',
                'do i=1,n\n do j=1,3\n  q(3*(i-1)+j)=x(i,j)\n enddo\nenddo\npdot=0d0\ncall pot\ne=pengygs')
        wrapper.write_text(code)
        obj = BUILD/(name+'.o')
        utility = BUILD/'utility.o'
        import sys
        flags = ['-O2', '-std=legacy', '-fno-align-commons', '-ffixed-line-length-72']
        flags.extend(gfortran_legacy_argument_flags())
        if sys.platform != 'darwin':flags.append('-fPIC')
        for src, target in [(SOURCE/(name+'.f'), obj), (SOURCE/'utility.f', utility)]:
            subprocess.run(['gfortran', *flags, '-c', str(src), '-o', str(target)], check=True)
        library = BUILD/(name+'_wrapped.dylib')
        subprocess.run(['gfortran', *fortran_library_link_flags(), '-fno-align-commons',
                        str(wrapper), str(obj), str(utility), '-o', str(library)], check=True)
        self.lib = ctypes.CDLL(str(library))
        self.fn = self.lib.matrix_pes_energy
        self.fn.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64, flags='F_CONTIGUOUS'),
                            ctypes.POINTER(ctypes.c_double)]

    def __call__(self, xyz):
        xyz = np.asfortranarray(xyz, dtype=np.float64)
        result = ctypes.c_double()
        self.fn(len(xyz), xyz, ctypes.byref(result))
        return result.value*EH_KCAL


def gradient(fn, x, h=2.e-5):
    x = np.asarray(x)
    eye = np.eye(x.size)*h
    return np.array([(fn(x+d)-fn(x-d))/(2*h) for d in eye])


def hessian(fn, xyz, h):
    x = np.asarray(xyz).ravel()
    f = lambda p: fn(p.reshape(xyz.shape))
    eye = np.eye(len(x))*h
    matrix = np.empty((len(x), len(x)))
    f0 = f(x)
    for i, a in enumerate(eye):
        matrix[i,i] = (f(x+a)-2*f0+f(x-a))/h**2
        for j in range(i):
            b = eye[j]
            matrix[i,j] = matrix[j,i] = (f(x+a+b)-f(x+a-b)-f(x-a+b)+f(x-a-b))/(4*h*h)
    return matrix


def frequency_check(fn, xyz, masses):
    spectra = []
    for h in [4.e-4, 2.e-4, 1.e-4]:
        H = hessian(fn, xyz, h)/EH_KCAL*BOHR_ANG**2
        weights = np.repeat(masses, 3)
        H = H/np.sqrt(weights[:,None]*weights[None,:])
        eig = np.linalg.eigvalsh(H)
        spectra.append(dict(step_A=h, signed_frequencies_cm=(np.sign(eig)*np.sqrt(abs(eig))*5140.4871437158).tolist()))
    return spectra


def methane_xyz(p):
    ch, hh, spectator, theta = p
    angles = np.arange(3)*2*np.pi/3
    xyz = np.zeros((6,3))
    xyz[0,2] = ch
    xyz[2:5,0] = spectator*np.sin(theta)*np.cos(angles)
    xyz[2:5,1] = spectator*np.sin(theta)*np.sin(angles)
    xyz[2:5,2] = spectator*np.cos(theta)
    xyz[5,2] = ch+hh
    return xyz


def qualify_methane():
    pes = Surface('ch52008')
    f = lambda p: pes(methane_xyz(p))
    sol = root(lambda p: gradient(f,p), [1.34,.90,1.09,1.82], tol=1.e-9)
    xyz = methane_xyz(sol.x)
    react = minimize_scalar(lambda r:f([r,15.,r,np.arccos(-1/3)]), bounds=(1.02,1.17), method='bounded')
    product = root(lambda p:gradient(lambda v:f([15.,v[0],v[1],np.pi/2]),p), [.7424,1.08])
    er = react.fun
    ep = f([15.,product.x[0],product.x[1],np.pi/2])
    et = pes(xyz)
    rng = np.random.default_rng(724)
    Q,_ = np.linalg.qr(rng.normal(size=(3,3)))
    rotated = xyz@Q+np.array([.23,-.51,.72])
    return dict(surface='ch52008', root_success=bool(sol.success),
        root_message=sol.message, parameters=sol.x.tolist(), xyz_A=xyz.tolist(),
        energy_kcal=et, reactant_energy_kcal=er, product_energy_kcal=ep,
        forward_classical_barrier_kcal=et-er, reverse_classical_barrier_kcal=et-ep,
        reaction_energy_kcal=ep-er, asymptote_separation_A=15.,
        gradient_max_kcal_per_A=float(max(abs(gradient(lambda v:pes(v.reshape(6,3)),xyz.ravel())))),
        rotation_translation_energy_error_kcal=abs(pes(rotated)-et),
        spectrum=frequency_check(pes,xyz,[MASS_H,12.,MASS_H,MASS_H,MASS_H,MASS_H]))


def ethane_seed():
    xyz = np.zeros((9,3));xyz[1,0]=1.501
    for k,a in enumerate(np.arange(3)*2*np.pi/3):
        xyz[2+k] = [-1.09/3,1.09*np.sqrt(8/9)*np.sin(a),1.09*np.sqrt(8/9)*np.cos(a)]
        xyz[5+k] = xyz[1]+[1.09/3,1.09*np.sqrt(8/9)*np.sin(a+np.pi/3),1.09*np.sqrt(8/9)*np.cos(a+np.pi/3)]
    direction=xyz[2]/np.linalg.norm(xyz[2])
    xyz[2]=1.322*direction
    xyz[8]=(1.322+.910)*direction
    return xyz


def qualify_ethane():
    pes = Surface('C2H6H-rev2019')
    xyz = ethane_seed()
    # Remove six translation/rotation coordinates: C1 origin, C2 on x, H1 in xz.
    mask = np.ones((9,3),dtype=bool)
    mask[0,:]=False;mask[1,1:]=False;mask[2,1]=False
    def unpack(p):
        v=xyz.copy();v[mask]=p;return v
    f=lambda p:pes(unpack(p))
    sol=root(lambda p:gradient(f,p),xyz[mask],jac=lambda p:hessian(f,p,2.e-4),tol=1.e-8)
    point=unpack(sol.x)
    direction=xyz[2]/np.linalg.norm(xyz[2])
    energies=[]
    for product in [False,True]:
        guess=point.copy()
        if product:
            guess[2]=15.*direction
            guess[8]=(15.+.74239)*direction
        else:
            guess[2]=1.089*direction
            guess[8]=15.*direction
        active=mask.copy();active[8]=False
        if product:
            active[2]=False
        def unpack_fragment(p):
            v=guess.copy();v[active]=p;return v
        fun=lambda p:pes(unpack_fragment(p))
        opt=minimize(fun,guess[active],jac=lambda p:gradient(fun,p),method='BFGS',
                     options=dict(gtol=2.e-6,maxiter=300))
        geometry=unpack_fragment(opt.x)
        energies.append(dict(energy_kcal=float(opt.fun),optimization_success=bool(opt.success),
            gradient_max_active=float(max(abs(gradient(fun,opt.x)))),xyz_A=geometry.tolist()))
    et=pes(point)
    return dict(surface='C2H6H-rev2019',root_success=bool(sol.success),root_message=sol.message,
        xyz_A=point.tolist(),energy_kcal=et,finite_separation_fragment_checks=energies,
        forward_classical_barrier_kcal=et-energies[0]['energy_kcal'],
        reverse_classical_barrier_kcal=et-energies[1]['energy_kcal'],
        product_HH_distance_fixed_A=.74239,asymptote_separation_A=15.,
        gradient_max_kcal_per_A=float(max(abs(gradient(lambda v:pes(v.reshape(9,3)),point.ravel())))),
        spectrum=frequency_check(pes,point,[12.,12.]+[MASS_H]*7))


if __name__ == '__main__':
    results=dict(machine='local laptop', units='angstrom, kcal/mol, cm^-1',
        numerical_stationary_point_checks=True, thermal_rate_validation=False, models={})
    for name,fn in [('H_CH4',qualify_methane),('H_C2H6',qualify_ethane)]:
        results['models'][name]=fn()
        print(name,json.dumps(results['models'][name]),flush=True)
        (REPORT/'public_pes_stationary_checks.json').write_text(json.dumps(results,indent=2)+'\n')
