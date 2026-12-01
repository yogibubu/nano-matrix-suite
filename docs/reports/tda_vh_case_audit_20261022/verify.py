"""Independent reconverged energy finite differences of selected VH curvatures."""
from pathlib import Path
import sys,json,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
from matrix_gfn2.basis import contracted_overlap
from matrix_apoc.state import ExcitedState,transition_density_overlap
p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--environment',required=True);p.add_argument('--root',type=int,default=1);args=p.parse_args()
OUT=Path(__file__).parent/args.case/args.environment
lines=(OUT/'geometry.xyz').read_text().splitlines()[2:];atoms=[s.split()[0] for s in lines]
y=np.load(OUT/'geometry.npz')['coordinates_bohr'];f=np.load(OUT/f'root_{args.root}.npz');Q=f['Q']
calc=GFN2Calculator(atoms,alpb_solvent='water' if args.environment=='water' else None,
    scf_energy_tolerance_hartree=1e-13,scf_wavefunction_tolerance_electron=1e-11,scf_mixer_tolerance=1e-11,maximum_scf_iterations=1000)
def evaluate(coords):
    g=calc.evaluate(coords/1.8897261254578281,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False)
    ex=grimme_xtb_stda(g.orbital_state,roots=20,spectral_range_ev=30.)
    assert ex.converged
    st=g.orbital_state;u=ex.amplitudes[args.root-1]
    tdm=np.einsum('pi,i,qi->pq',st.coefficients[:,ex.occupied_orbitals],u,st.coefficients[:,ex.virtual_orbitals])
    return g.energy_hartree+ex.excitation_energies_hartree[args.root-1],st,ex,ExcitedState(args.root,tdm)
e0,st0,ex0,d0=evaluate(y);orb0=_cartesian_basis_functions(st0)
values,vectors=np.linalg.eigh(f['F1']);results=[]
for mode in (0,len(values)-1):
    v=Q@vectors[:,mode];norm=np.linalg.norm(v);v/=norm;expected=values[mode]/norm**2
    for h in (.006,.003,.0015):
        energies=[];overlaps=[]
        for sign in (1,-1):
            e,st,ex,d=evaluate(y+sign*h*v.reshape(y.shape))
            assert np.array_equal(ex.occupied_orbitals,ex0.occupied_orbitals) and np.array_equal(ex.virtual_orbitals,ex0.virtual_orbitals) and ex.primary_count==ex0.primary_count
            orb=_cartesian_basis_functions(st)
            cross=st0.basis.spherical_to_cartesian.T@np.array([[contracted_overlap(i,j) for j in orb] for i in orb0])@st.basis.spherical_to_cartesian
            score,_=transition_density_overlap(d0,d,cross,overlap_reference=st0.overlap,overlap_candidate=st.overlap)
            assert score>.99,score
            overlaps.append(score);energies.append(e)
        fd=(sum(energies)-2*e0)/h**2
        item=dict(mode=mode,step_bohr=h,analytic_curvature=float(expected),energy_FD_curvature=float(fd),absolute_error=float(abs(expected-fd)),minimum_state_overlap=min(overlaps))
        results.append(item);print(json.dumps(item),flush=True)
report=dict(case=args.case,environment=args.environment,root=args.root,reference_total_energy_hartree=float(e0),curvatures=results,
    passed=all(r['absolute_error']<2e-5 for r in results if r['step_bohr']==.0015),scope='independent reconverged total-energy second differences; raw uncorrected native Hamiltonian, no fitted curvature')
(OUT/'independent_energy_curvature.json').write_text(json.dumps(report,indent=2)+'\n')
assert report['passed']
