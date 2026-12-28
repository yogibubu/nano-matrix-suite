"""Reproducible collinear BKMP3 reference for H+H2 and D+H2.

POTLIB's h3bkmp3 file identifies itself internally as BKMP2/surface950621.
The downloaded source is not edited. Coordinates are two adjacent bond
lengths in bohr; the third distance is their sum. All energies are hartree.
No bending, rotation or 3D translational factors belong in this 2D model.
"""
from pathlib import Path
import ctypes,hashlib,itertools,json,math,subprocess,sys
import os
import shlex
import numpy as np
from scipy.optimize import minimize_scalar
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from matrix_gf.harmonic import CM_PER_HARTREE

SOURCE_URL='https://comp.chem.umn.edu/potlib/src/H3/h3bkmp3.f'
SOURCE_SHA256='dbaee728a5f68405a43c9ec5a8b712bed608f63d6376e53e057791bdbfc30b37'
WORK=ROOT/'tmp/pdfs/clary_benchmarks/bkmp3'
REPORT=ROOT/'docs/reports/bkmp3_tunneling_20261024'
MASS_H=1.00782503223


def _fortran_build_command(source, library):
    """Honor FC and use argument-mismatch compatibility only with GNU 10+."""
    compiler=shlex.split(os.environ.get('FC') or 'gfortran')
    version=subprocess.check_output([*compiler,'-dumpversion'],text=True).strip()
    flags=['-fallow-argument-mismatch'] if int(version.split('.')[0])>=10 else []
    return [*compiler,'-O2','-std=legacy',*flags,'-ffixed-line-length-none',
            '-fPIC','-shared',str(source),'-o',str(library)]


class BKMP3:
    def __init__(self):
        source=ROOT/'benchmarks/clary_tunneling/public_pes/h3bkmp3.f'
        if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
            raise ValueError('POTLIB BKMP3 source fingerprint differs')
        WORK.mkdir(parents=True,exist_ok=True)
        library=WORK/'libbkmp3.dylib'
        if not library.exists() or library.stat().st_mtime<source.stat().st_mtime:
            subprocess.run(_fortran_build_command(source,library),check=True)
        self.lib=ctypes.CDLL(str(library));self.fn=self.lib.bkmp2_
        self.fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS'),
            ctypes.POINTER(ctypes.c_double),np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS'),ctypes.POINTER(ctypes.c_int)]

    def jet1(self,q):
        r,s=map(float,q)
        if min(r,s)<=0:raise ValueError('positive adjacent bonds required')
        energy=ctypes.c_double();gradient=np.zeros(3)
        self.fn(np.array([r,s,r+s]),ctypes.byref(energy),gradient,ctypes.byref(ctypes.c_int(1)))
        return energy.value+.174495770894,gradient[:2]+gradient[2]

    def __call__(self,q):return self.jet1(q)[0]

    def hessian(self,q,step=2.e-4):
        q=np.array(q,float);eye=np.eye(2)*step
        H=np.column_stack([(self.jet1(q+d)[1]-self.jet1(q-d)[1])/(2*step) for d in eye])
        return (H+H.T)/2

    def saddle(self):
        sol=minimize_scalar(lambda x:self([x,x]),bounds=(1.5,2.),method='bounded',options={'xatol':1e-14})
        return np.repeat(sol.x,2)

    def minimum(self,separation=30.):
        sol=minimize_scalar(lambda x:self([x,separation]),bounds=(1.1,1.7),method='bounded',options={'xatol':1e-14})
        return float(sol.x),float(sol.fun)


def metric(masses):
    a,b,c=np.asarray(masses,float)
    return np.array([[1/a+1/b,-1/b],[-1/b,1/b+1/c]])


def potential_jet(pes,point,step=.015,degree=8):
    """Overdetermined centered polynomial; independent step checks are required."""
    from math import factorial
    powers=[(i,j) for total in range(degree+1) for i in range(total+1) for j in [total-i]]
    nodes=np.array(list(itertools.product(np.linspace(-1,1,degree+1),repeat=2)))
    A=np.array([[x**i*y**j for i,j in powers] for x,y in nodes])
    origin=pes(point)
    values=np.array([pes(point+step*x)-origin for x in nodes])
    coeff=np.linalg.lstsq(A,values,rcond=None)[0]
    tensors=[]
    for order in range(1,5):
        out=np.empty((2,)*order)
        for ids in np.ndindex(out.shape):
            counts=(order-sum(ids),sum(ids));i=powers.index(counts)
            out[ids]=coeff[i]*factorial(counts[0])*factorial(counts[1])/step**order
        tensors.append(out)
    return tensors,float(max(abs(A@coeff-values)))


def json_value(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:json_value(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [json_value(v) for v in x]
    return x


# Literal transcription of Tables II and IV, not fitted targets.
PUBLISHED=dict(doi='10.1063/5.0254982',PES='POTLIB h3bkmp3 / surface950621',
    temperatures_K=[150.,200.,300.,600.,1000.,1500.],units='cm molecule^-1 s^-1',
    HHH=dict(exact=[.0038991,.10482,6.9109,867.67,7482.1,23931.],
        mVPT2=[.0047349,.12197,7.6711,905.46,7721.4,24410.],
        mYF=[.0028282,.08381,5.8327,796.53,7182.8,23421.]),
    DHH=dict(exact=[.00037023,.019798,2.2595,452.18,4633.1,15867.],
        mVPT2=[.00046467,.023757,2.6014,484.74,4832.3,16265.],
        mYF=[.00024351,.014519,1.8202,411.48,4418.5,15440.]))


def qualify_source():
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_trinity.transition_state import TransitionStateField,solve_transition_state_normal_form,transition_state_channel_matrix
    pes=BKMP3();q=pes.saddle();r,e0=pes.minimum()
    fits={str(h):potential_jet(pes,q,h) for h in [.015,.025,.04]}
    data=dict(schema='matrix.bkmp3.source_qualification.v1',source_url=SOURCE_URL,
        source_sha256=SOURCE_SHA256,source_internal_name='BKMP2 / surface950621',
        source_unmodified=True,harmonic_saddle_qualified=True,ordinary_quartic_jet_qualified=False,
        higher_derivative_control_status='Raw quartic refinement is not converged; analytic absolute-invariant audit is required.',
        saddle_bonds_bohr=q,reactant_bond_bohr=r,
        minimum_energy_hartree=e0,barrier_kcal_mol=(pes(q)-e0)*627.509474,
        derivative_controls={},isotopes={},published_reference=PUBLISHED)
    for label,masses in [('HHH',[MASS_H]*3),('DHH',[2*MASS_H,MASS_H,MASS_H])]:
        fields=[];matrices=[]
        for h,(jets,residual) in fits.items():
            g,H,C,Q=jets;G=metric(masses)
            source=SonicVPT2Input(H,C,Q,G,np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete')
            from matrix_trinity.transition_state_coordinates import modalize_transition_state
            w,cubic,quartic,g1,g2=modalize_transition_state(source)
            # Restore algebraic permutation symmetry after floating-point contractions.
            # Record the change rather than alter the library's validation tolerance.
            def symmetric(tensor):
                return sum(tensor.transpose(perm) for perm in itertools.permutations(range(tensor.ndim)))/math.factorial(tensor.ndim)
            cubic_sym=symmetric(cubic);quartic_sym=symmetric(quartic)
            symmetry_roundoff=max(np.max(abs(cubic-cubic_sym)),np.max(abs(quartic-quartic_sym)))
            field=TransitionStateField(w,cubic_sym,quartic_sym,g1,g2,0.,'complete',
                (pes(q)-e0)*CM_PER_HARTREE,'BKMP3:'+label)
            nf=solve_transition_state_normal_form(field)
            mats=np.array([transition_state_channel_matrix(nf,I,[[0],[1],[2]]) for I in [-.1,0.,.1]])
            matrices.append(mats)
            fields.append(dict(step_bohr=float(h),fit_residual_hartree=residual,permutation_roundoff_cm=float(symmetry_roundoff),
                signed_frequencies_cm=field.signed_frequencies_cm,channel_matrix_at_action_zero_cm=mats[1].real,
                ground_action_linear_cm=float((mats[2,0,0]-mats[0,0,0]).real/.2),
                ground_action_quadratic_cm=float((mats[2,0,0]+mats[0,0,0]-2*mats[1,0,0]).real/.02)))
        data['isotopes'][label]=dict(masses_amu=masses,local_controls=fields,
            maximum_channel_matrix_step_change_cm=float(max(np.max(abs(v-matrices[-1])) for v in matrices[:-1])))
    h=1e-5;fd=np.array([(pes(q+np.eye(2)[i]*h)-pes(q-np.eye(2)[i]*h))/(2*h) for i in range(2)])
    data['gradient_difference_at_saddle']=max(abs(fd-pes.jet1(q)[1]))
    REPORT.mkdir(parents=True,exist_ok=True)
    (REPORT/'source_qualification.json').write_text(json.dumps(json_value(data),indent=2)+'\n')
    print(json.dumps(json_value(data),indent=2))
    return data


if __name__=='__main__':qualify_source()
