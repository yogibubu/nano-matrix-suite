"""Prepare, but never execute, ORCA ESD FC comparisons from existing FCHK fields."""
import argparse,json,socket
from pathlib import Path
import numpy as np
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_chem.topology.elements import atomic_symbol
from matrix_orca.parsers import hessian_input_from_orca_hessian_file


def write_hessian(path,data):
 from matrix_orca.hessian_io import write_orca_hessian
 normal=cartesian_normal_modes_from_hessian(data['hessian_hartree_per_bohr2'],data['masses_amu'],data['coordinates_bohr'])
 if np.any(normal.frequencies_cm<=0):raise ValueError('Stable modes required for this benchmark')
 write_orca_hessian(path,**{k:data[k] for k in ('hessian_hartree_per_bohr2','masses_amu','coordinates_bohr','atomic_numbers','energy_hartree')})
 check=hessian_input_from_orca_hessian_file(path)
 error=float(np.max(abs(check.cartesian_hessian-data['hessian_hartree_per_bohr2'])))
 if error>1e-11:raise RuntimeError('ORCA Hessian round-trip failed')
 return dict(modes=len(normal.frequencies_cm),minimum_frequency_cm=float(min(normal.frequencies_cm)),hessian_roundtrip_maximum_error_au=error,source_fchk_sha256=data['sha256'])


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('--expected-host',required=True);p.add_argument('--case',required=True);p.add_argument('--noiter',action='store_true',help='Prepare NOITER only after explicit keyword approval');p.add_argument('--fields',nargs=3,required=True,help='Ground, excited-minimum, vertical-property FCHK paths relative to root');a=p.parse_args()
 if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
 if Path(a.case).name!=a.case or a.case in ('.','..'):raise ValueError('Case directory name required')
 a.output.mkdir(parents=True,exist_ok=True)
 sources={a.case:a.fields}
 report=dict(schema='sati.orca_esd.prepared_comparison.v1',host=socket.getfqdn(),status='prepared-awaiting-explicit-keyword-approval',new_electronic_jobs=0,execute=False,cases={})
 for name,files in sources.items():
  field=[read_gaussian_vibronic_data(a.root/f) for f in files]
  folder=a.output/name;folder.mkdir(exist_ok=True)
  audit=[write_hessian(folder/f'{state}.hess',d) for state,d in zip(('S0','S1'),field[:2])]
  xyz=field[0]['coordinates_bohr']*.52917721092
  (folder/'S0.xyz').write_text(str(len(xyz))+'\nExisting ground-state minimum\n'+'\n'.join(f'{atomic_symbol(int(z))} '+' '.join(f'{x:.14f}' for x in v) for z,v in zip(field[0]['atomic_numbers'],xyz))+'\n')
  gap=(field[1]['energy_hartree']-field[0]['energy_hartree'])*219474.6313705
  mu=field[2]['electronic']['transition_dipole_au'];case=dict(audit=audit,gap_cm=gap,transition_dipole_au=mu.tolist(),inputs=[])
  for fs in (512,1024):
   text=f'''! ESD(ABS){' NOITER' if a.noiter else ''}
%esd
  GSHESSIAN "S0.hess"
  ESHESSIAN "S1.hess"
  DELE {gap:.12f}
  TDIP {mu[0]:.15g},{mu[1]:.15g},{mu[2]:.15g}
  DOHT FALSE
  USEJ TRUE
  SAMEFREQ FALSE
  COORDSYS CART
  TCUTFREQ 0
  IFREQFLAG LEAVE
  TEMP 0
  LINES GAUSS
  LINEW 235.482004503095
  MAXTIME {fs/.024188843265857:.12f}
  NPOINTS {int(fs/.25)*2}
  SPECRANGE {gap-5000:.8f},{gap+16000:.8f}
  SPECRES 5
  PRINTLEVEL 2
end
* xyzfile 0 1 S0.xyz
'''
   path=folder/f'{name}-{fs}fs.inp';path.write_text(text);case['inputs'].append(str(path))
  report['cases'][name]=case
 report['comparison_scope']='Initial FC baseline in state-specific Cartesian coordinates; SATI rebuilt from the same Cartesian Hessians and geometries. Linewidth/time-grid conventions must be verified from ESD output before matched timing. No FC+HT equivalence claim is made by an FC control.'
 (a.output/'proposal.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
