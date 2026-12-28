"""POTLIB WHB2017 conventional H2CO -> H2+CO molecular-channel controls.

Remote-host execution, unmodified archived coefficients. Energies kcal/mol, coordinates
angstrom; fixed atom order C,O,H,H. Not a total photodissociation branching model.
"""
from pathlib import Path
import ctypes,json,subprocess,sys
from functools import lru_cache
from itertools import product,combinations_with_replacement
from math import factorial
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
import numpy as np
from scipy.optimize import root,minimize
from qualify_public_pes import (gradient,hessian,EH_KCAL,MASS_H,
    gfortran_legacy_argument_flags,fortran_library_link_flags)
from start_molecular_rates import modes
from h_ch4_internal_path import adaptive_irc

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).with_name('public_pes')/'h2co'
BUILD=ROOT/'tmp/pdfs/clary_benchmarks/h2co_build'
REPORT=ROOT/'docs/reports/clary_applications_20261024'
MASSES=np.array([12.,15.99491461957,MASS_H,MASS_H])


class FormaldehydeSurface:
    def __init__(self):
        BUILD.mkdir(parents=True,exist_ok=True)
        link=BUILD/'H2CO'
        if not link.exists():link.symlink_to(SOURCE.resolve(),target_is_directory=True)
        wrapper=BUILD/'wrapper.f90'
        wrapper.write_text('''subroutine energy(x,e) bind(C,name="matrix_h2co_energy")
use iso_c_binding
implicit none
real(c_double),intent(in)::x(4,3)
real(c_double),intent(out)::e
real(c_double)::xx(3,4)
logical,save::first=.true.
character(len=1024)::path
path="'''+str(BUILD)+'''"
if(first)then
call pes_init(path)
first=.false.
endif
xx=transpose(x)/0.529177211d0
call getpot(xx,e,path)
end subroutine
''')
        library=BUILD/'pes.dylib'
        subprocess.run(['gfortran','-O2','-std=legacy',*gfortran_legacy_argument_flags(),
            '-ffree-line-length-none','-fdefault-real-8','-fdefault-double-8',*fortran_library_link_flags(),str(SOURCE/'H2CO_PIP.f90'),
            str(wrapper),'-o',str(library)],cwd=BUILD,check=True)
        self.lib=ctypes.CDLL(str(library));self.fn=self.lib.matrix_h2co_energy
        self.fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,shape=(4,3),flags='F_CONTIGUOUS'),ctypes.POINTER(ctypes.c_double)]

    def __call__(self,xyz):
        xyz=np.asfortranarray(xyz,dtype=np.float64)
        if xyz.shape!=(4,3) or not np.all(np.isfinite(xyz)):raise ValueError('finite COHH geometry required')
        out=ctypes.c_double();self.fn(xyz,ctypes.byref(out));return out.value*EH_KCAL


def reference_examples(pes):
    examples=[(np.array([[1.14626943182921,0,0],[-1.14353866375614,0,0],[2.25017740511851,1.76538615686980,0],[2.25017740511851,-1.76538615686980,0]]),-3.173133649170268e-6),
      (np.array([[.261091317271915,.157858655988450,1.30195681218194],[-.404360431386852,-.0853229826693148,-1.19800478856791],[.829929059653008,-2.09299597299202,1.69920448167626],[2.47879475109462,1.56753783705641,1.81182417225238]]),.118666057409911)]
    # Match the callable source's documented angstrom/bohr conversion exactly.
    errors=[abs(pes(x*.529177211)/EH_KCAL-e) for x,e in examples]
    if max(errors)>1e-10:raise ValueError(f'POTLIB reference energies failed: {errors}')
    return errors


def planar(q):
    co,xh,yh,xh2,yh2=q
    return np.array([[0.,0.,0.],[co,0.,0.],[xh,yh,0.],[xh2,yh2,0.]])


def stationary(pes):
    fun=lambda q:pes(planar(q))
    seed=np.array([1.17,1.67*np.cos(np.deg2rad(113.4)),1.67*np.sin(np.deg2rad(113.4)),
                   1.093*np.cos(np.deg2rad(163.)),1.093*np.sin(np.deg2rad(163.))])
    ts=root(lambda q:gradient(fun,q,h=2e-5),seed,jac=lambda q:hessian(fun,q,2e-4),tol=1e-9)
    minimum=minimize(fun,[1.21,-.59,.94,-.59,-.94],jac=lambda q:gradient(fun,q),method='BFGS',options=dict(gtol=2e-6))
    records={}
    for name,result in [('saddle',ts),('minimum',minimum)]:
        xyz=planar(result.x);frequencies,vectors=modes(pes,xyz,MASSES)
        grad=float(max(abs(gradient(fun,result.x))))
        expected=1 if name=='saddle' else 0
        if grad>1e-4 or np.count_nonzero(frequencies < -1)!=expected:raise ValueError(f'{name} not qualified: {grad} {frequencies}')
        records[name]=dict(xyz_A=xyz.tolist(),energy_kcal=pes(xyz),gradient_max=grad,
                          signed_frequencies_cm=frequencies.tolist(),optimizer_success=bool(result.success))
        print(name,records[name],flush=True)
    records['forward_classical_barrier_kcal']=records['saddle']['energy_kcal']-records['minimum']['energy_kcal']
    return records


def finite_jet(fun,n,step):
    """Tensor-product seven-point derivatives through order four with caching.

    Orders one/two have leading error O(h^6); third/fourth O(h^4).
    Independent step refinement is required, especially for quartic constants.
    """
    nodes=np.arange(-3,4);vand=np.array([nodes.astype(float)**j for j in range(7)])
    weights={}
    for order in range(1,5):
        rhs=np.zeros(7);rhs[order]=factorial(order)
        w=np.linalg.solve(vand,rhs)
        weights[order]=[(int(i),float(v)) for i,v in zip(nodes,w) if abs(v)>1e-12]
    origin=fun(np.zeros(n))
    @lru_cache(None)
    def energy(key):return fun(step*np.array(key))-origin
    tensors=[]
    for order in range(1,5):
        values={}
        for indices in combinations_with_replacement(range(n),order):
            powers={i:indices.count(i) for i in set(indices)}
            answer=0.
            for terms in product(*(weights[d] for d in powers.values())):
                key=[0]*n;weight=1.
                for i,(node,w) in zip(powers,terms):key[i]=node;weight*=w
                answer+=weight*energy(tuple(key))
            values[indices]=answer/step**order
        tensor=np.empty((n,)*order)
        for indices in np.ndindex(tensor.shape):tensor[indices]=values[tuple(sorted(indices))]
        tensors.append(tensor)
    return tensors,None


def path_checks(pes,xyz,frequencies,vectors,definition):
    from smith_cs_path import cs_transverse_modes
    roots=np.repeat(np.sqrt(MASSES),3);records=[]
    for sign in [-1,1]:
        sol,descent=adaptive_irc(pes,xyz,MASSES,vectors[:,0],sign,length=.5,max_step=.01)
        for arc in [.01,.135,.26,.385,.51]:
            x=sol.sol(arc);point=(x/roots).reshape(4,3)
            inside=cs_transverse_modes(pes,point,MASSES,definition)
            cart,_=modes(pes,point,MASSES,descent(arc,x))
            records.append(dict(branch=sign,arc_A_sqrt_amu=arc,energy_kcal=pes(point),
                xyz_A=point.tolist(),internal_frequencies_cm=inside['frequencies_cm'].tolist(),
                cartesian_frequencies_cm=cart.tolist()))
    for record in records:
        if min(record['internal_frequencies_cm'])<0:
            point=np.array(record['xyz_A'])
            record['negative_internal_step_refinement_cm']={str(h):cs_transverse_modes(pes,point,MASSES,definition,step=h,b_step=h)['frequencies_cm'].tolist() for h in [4e-4,2e-4,1e-4]}
    return records


def run():
    pes=FormaldehydeSurface();errors=reference_examples(pes)
    result=dict(schema='matrix.h2co_elimination.validation.v1',surface='WHB2017/POTLIB H2CO',
        reference='10.1098/rsta.2016.0194',reference_example_errors_hartree=errors,
        molecular_rate_qualified=False,validation_limitations=['finite IRC and local intrinsic frozen-bath models only; no completed molecular rates','Cs maximum group fixed at saddle and maintained along path; no higher endpoint symmetry imposed'],**stationary(pes))
    REPORT.mkdir(parents=True,exist_ok=True)
    xyz=np.array(result['saddle']['xyz_A']);frequencies,vectors=modes(pes,xyz,MASSES)
    from smith_cs_path import build_cs_saddle_definition,SmithCsChart,cs_transverse_modes
    definition=build_cs_saddle_definition(xyz,['C','O','H','H'],BUILD/'smith_cs')
    from matrix_smith.gic_serialization import gic_definition_json
    (REPORT/'h2co_smith_cs_definition.json').write_text(gic_definition_json(definition)+'\n')
    result['coordinate_contract']=dict(owner='SMITH',maximum_point_group='Cs',reference='saddle',
        retained_plane='molecular plane, identity atom permutation',irreps=[g.irrep for g in definition.gics],
        rank=definition.rank,reference_coordinates_A=definition.reference_coordinates_angstrom)
    result['path_checks']=path_checks(pes,xyz,frequencies,vectors,definition)
    result['cs_path_step_checks']=[]
    for record in result['path_checks']:
        point=np.array(record['xyz_A'])
        refined=cs_transverse_modes(pes,point,MASSES,definition,step=4e-4,b_step=4e-4)
        result['cs_path_step_checks'].append(dict(branch=record['branch'],arc=record['arc_A_sqrt_amu'],
            frequencies_cm=refined['frequencies_cm'].tolist(),step_A=4e-4,
            maximum_change_cm=float(max(abs(refined['frequencies_cm']-record['internal_frequencies_cm'])))))
    result['saddle_frequency_step_checks']=[dict(step_A=h,frequencies_cm=modes(pes,xyz,MASSES,step=h)[0].tolist()) for h in [4e-4,2e-4,1e-4]]
    from reduced_molecular_models import solve_model,KANG,CM_KCAL
    L=vectors/np.repeat(np.sqrt(MASSES),3)[:,None]*np.sqrt(KANG/abs(frequencies))[None,:]
    force=lambda z:gradient(lambda x:pes(x.reshape(4,3)),z.ravel(),h=1e-4)@L*CM_KCAL
    delta=(.06*L[:,0]).reshape(4,3)
    arr=(force(xyz+delta)-2*force(xyz)+force(xyz-delta))/.06**2
    ranking=np.argsort(-abs(arr[1:]))+1
    result.update(cubic_reactive_couplings_cm=arr.tolist(),active_mode_ranking=ranking.tolist(),
        reduced_model_convention='intrinsic frozen-bath Eckart slices, full 6D vibrational slice is not full rovibrational dynamics',models=[])
    path=REPORT/'h2co_elimination_validation.json';path.write_text(json.dumps(result,indent=2)+'\n')
    for dimension in [2,4,6]:
        active=[0]+ranking[:dimension-1].tolist()
        for chart in ['cartesian','internal']:
            for step in ([.04,.055,.07] if dimension==6 else [.04,.055]):
                row=solve_model(pes,xyz,MASSES,frequencies,vectors,active,chart,step,jet_builder=finite_jet,
                    internal_chart=SmithCsChart(definition,xyz,MASSES) if chart=='internal' else None)
                row['jet_method']='seven-point finite derivatives';result['models'].append(row)
                path.write_text(json.dumps(result,indent=2)+'\n')
                print('MODEL',dimension,chart,step,row['ground_shift_from_full_harmonic_bath_cm'],flush=True)
    path=REPORT/'h2co_elimination_validation.json';path.write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':run()
