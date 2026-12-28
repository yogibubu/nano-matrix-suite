#!/usr/bin/env python3
"""Prepare independent ZAFF modal states on Oracle, reusing the native projector."""
import argparse,hashlib,json,resource,signal,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--campaign',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
 p.add_argument('--overlay',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--basis-controls',type=int,nargs=2,default=[48,64])
 p.add_argument('--quadrature-controls',type=int,nargs=2,default=[112,144])
 p.add_argument('--qualification-levels',type=int,default=16)
 a=p.parse_args()
 if (not 15<=a.basis_controls[0]<a.basis_controls[1]<=128
       or not 1<=a.qualification_levels<=a.basis_controls[0]+1
       or any(q<=c+1 for c,q in zip(a.basis_controls,a.quadrature_controls))):
  p.error('bounded increasing bases, supporting quadratures and valid qualified-level count required')
 if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
 resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
 def deadline(*_):raise TimeoutError('120 second independent-mode acquisition budget')
 signal.signal(signal.SIGALRM,deadline);signal.alarm(120)
 a.output.mkdir(exist_ok=False,parents=True)
 sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
 from matrix_trinity.vibronic_independent_modes import solve_independent_native_modes
 from matrix_architect.native_pic_field import load_native_pic_field
 from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
 from matrix_gf.harmonic import CM_PER_HARTREE
 manifest=json.loads((a.source/'paper-models/manifest.json').read_text())
 selected={r['state']:r for r in manifest['states']}
 start=time.perf_counter();report=dict(completed=False,host=socket.gethostname(),memory_gib=128,
  threads=4,new_electronic_points=0,product_hamiltonian_constructed=False,states=[])
 try:
  with threadpool_limits(4):
   for label,rel,active in [('S0','final/S0',[19,21,22]),('T1','T1-final/T1',[9,18,22])]:
    field_path=Path(selected[label]['field']);digest=hashlib.sha256(field_path.read_bytes()).hexdigest()
    if digest!=selected[label]['field_sha256']:raise ArithmeticError('Frozen field differs')
    field=load_native_pic_field(field_path);plan=CompiledNativeEnergyPlan(field)
    with np.load(a.source/rel/'one-dimensional/frame.npz') as d:
     geometry=d['reference_angstrom'];displacements=d['displacements_angstrom'];frequencies=d['frequencies_cm']
    origin=field.energy(geometry);modes=np.setdiff1d(np.arange(27),active)
    def potential(q):
     xyz=geometry+np.einsum('pm,mac->pac',q,displacements)
     return (plan.energies(xyz,workers=4)-origin)*CM_PER_HARTREE
    solutions=[];timings=[]
    for cap,quad in zip(a.basis_controls,a.quadrature_controls):
     begin=time.perf_counter()
     states=solve_independent_native_modes(frequencies,potential,potential_identifier=digest,
        modes=modes,maximum_quanta=cap,quadrature_points=quad)
     timings.append(time.perf_counter()-begin);solutions.append(states)
     arrays={'modes':modes,'frequencies_cm':frequencies[modes]}
     for i,state in enumerate(states):
      arrays[f'energies_{i}']=state.energies_cm;arrays[f'vectors_{i}']=state.eigenvectors;arrays[f'basis_{i}']=state.basis
     np.savez_compressed(a.output/f'{label}-ho{cap}.npz',**arrays)
    changes=[]
    for mode,old,new in zip(modes,*solutions):
     fidelity=abs(np.sum(old.eigenvectors[:,:16].conj()*new.eigenvectors[:len(old.basis),:16],axis=0))**2
     count=a.qualification_levels
     qualified_fidelity=abs(np.sum(old.eigenvectors[:,:count].conj()*new.eigenvectors[:len(old.basis),:count],axis=0))**2
     changes.append(dict(mode_1based=int(mode+1),ground_energy_cm=float(new.energies_cm[0]),
        fundamental_cm=float(new.energies_cm[1]-new.energies_cm[0]),
        harmonic_frequency_cm=float(frequencies[mode]),
        ground_energy_change_cm=float(new.energies_cm[0]-old.energies_cm[0]),
        maximum_first16_energy_change_cm=float(np.max(abs(new.energies_cm[:16]-old.energies_cm[:16]))),
        minimum_first16_fidelity=float(fidelity.min()),qualified_levels=count,
        maximum_qualified_energy_change_cm=float(np.max(abs(new.energies_cm[:count]-old.energies_cm[:count]))),
        minimum_qualified_fidelity=float(qualified_fidelity.min())))
    zpe=float(sum(s.energies_cm[0] for s in solutions[-1]));harmonic_zpe=float(.5*frequencies[modes].sum())
    report['states'].append(dict(state=label,field_sha256=digest,active_modes_1based=(np.array(active)+1).tolist(),
       independent_modes_1based=(modes+1).tolist(),number_of_independent_modes=len(modes),
       acquisition_seconds=timings,one_dimensional_basis_sizes=[c+1 for c in a.basis_controls],quadrature_orders=a.quadrature_controls,
       spectator_ground_energy_cm=zpe,harmonic_spectator_zpe_cm=harmonic_zpe,
       spectator_zpe_correction_cm=zpe-harmonic_zpe,modal_controls=changes,
       all_eigenvectors_retained=True,convergence_certified=False))
    print(json.dumps(dict(state=label,seconds=timings,zpe_correction_cm=zpe-harmonic_zpe)),flush=True)
   report['completed']=True
 finally:
  report['elapsed_seconds']=time.perf_counter()-start
  (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
