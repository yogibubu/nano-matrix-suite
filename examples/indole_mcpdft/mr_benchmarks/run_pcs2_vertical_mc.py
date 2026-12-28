"""Frozen PCS2 geometry control with the adopted MC energy and state spaces.

Reuses the qualified reference projection, native CASSCF, on-top channel
integrator and common-coefficient owner. No solvent, new active-space
selection, threshold change, or geometry optimization is introduced.
"""
import argparse,hashlib,itertools,json,platform,subprocess
from pathlib import Path
import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from pyscf import fci,gto,lib,mcscf,scf
from threadpoolctl import threadpool_limits
from matrix_smith.curvilinear_tunneling import mass_eckart_align
from natural_static_measure import indices
from pbe_family_bridge import coefficients,state_energy
from run_atomic_sfaee import evaluate
EV=27.211386245988

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def graph(symbols,xyz):
 block=str(len(symbols))+'\n\n'+'\n'.join(s+' '+' '.join(f'{v:.12f}' for v in x) for s,x in zip(symbols,xyz))+'\n'
 mol=Chem.MolFromXYZBlock(block);assert mol is not None
 rdDetermineBonds.DetermineConnectivity(mol)
 g=nx.Graph();g.add_nodes_from((i,{'element':s}) for i,s in enumerate(symbols));g.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in mol.GetBonds());return g

def main():
 p=argparse.ArgumentParser();p.add_argument('molecule',choices=['indole','pyridine']);p.add_argument('geometry',type=Path);p.add_argument('source',type=Path);p.add_argument('source_checkpoint',type=Path);p.add_argument('output',type=Path);p.add_argument('--inspect-only',action='store_true');a=p.parse_args()
 assert platform.node()=='oracle.sns.it' or (platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14')
 lib.num_threads(8);limits=(threadpool_limits(limits=1,user_api='blas'),threadpool_limits(limits=8,user_api='openmp'))
 a.output.mkdir(parents=True,exist_ok=True);identity=a.output/'request.json';wave=a.source/'wavefunction.npz';oldmol=lib.chkfile.load_mol(str(a.source_checkpoint));z=np.load(wave)
 electrons,ncas=(10,9) if a.molecule=='indole' else (8,7);labels=['S0','Lb','La'] if a.molecule=='indole' else ['A1','B1','B2']
 source_hash=sha(wave);request=dict(molecule=a.molecule,geometry_source='LCB26/geometries/PCS2/'+a.molecule+'.xyz',geometry_sha256=sha(a.geometry),source_wavefunction_sha256=source_hash,source_checkpoint_sha256=sha(a.source_checkpoint),driver_sha256=sha(__file__),coefficient_owner_sha256=sha(coefficients.__code__.co_filename),energy_owner_sha256=sha(evaluate.__code__.co_filename),CAS=[electrons,ncas],basis='jun-cc-pVTZ (identical source basis)',weights=[1/3]*3,labels=labels,SCF_tolerance=1e-10,CASSCF_tolerance=1e-8,FCI_tolerance=1e-10,max_macro_cycles=60,grid_level=4,threads=8,model='b=1/(5-2*chi), chi=min(1,(D/(2/3))**6), a=1/5',geometry_optimization=False,solvent=False)
 if identity.exists():
  previous=json.loads(identity.read_text())
  if previous!=request:
   changed={k for k in set(previous)|set(request) if previous.get(k)!=request.get(k)}
   assert changed=={'driver_sha256'} and not (a.output/'rhf.chk').exists()
   save(a.output/'request_before_input_qualification.json',previous);save(identity,request)
 else:save(identity,request)
 if (a.output/'result.json').exists():assert json.loads((a.output/'result.json').read_text())['status']=='PASS';return
 lines=a.geometry.read_text().splitlines();rows=[r.split() for r in lines[2:] if r.strip()];assert len(rows)==int(lines[0])==oldmol.natm
 symbols=[r[0] for r in rows];xyz=np.array([[float(x) for x in r[1:4]] for r in rows]);oldxyz=oldmol.atom_coords()*lib.param.BOHR;olds=[oldmol.atom_symbol(i) for i in range(oldmol.natm)]
 matcher=nx.algorithms.isomorphism.GraphMatcher(graph(olds,oldxyz),graph(symbols,xyz),node_match=lambda x,y:x['element']==y['element'])
 candidates=[]
 for mapping in matcher.isomorphisms_iter():
  order=[mapping[i] for i in range(oldmol.natm)];aligned,rotation=mass_eckart_align(xyz[order],oldxyz,oldmol.atom_mass_list(),return_rotation=True);candidates.append((float(np.linalg.norm(aligned-oldxyz)),order,aligned,rotation))
 assert candidates,'PCS2/source molecular graphs differ'
 rms,order,aligned,rotation=min(candidates,key=lambda row:row[0]);assert max(np.linalg.norm(aligned-oldxyz,axis=1))<.2
 np.testing.assert_allclose(np.linalg.norm(xyz[order,None]-xyz[np.array(order)[None,:]],axis=-1),np.linalg.norm(aligned[:,None]-aligned[None,:],axis=-1),atol=1e-12,rtol=0)
 mol=oldmol.copy();mol.output=str(a.output/'native.log');mol.stdout=open(mol.output,'a');mol.set_geom_(aligned,unit='Angstrom');mol.max_memory=64000
 save(a.output/'geometry_alignment.json',dict(PCS2_atom_indices_in_reference_order=order,rotation=rotation.tolist(),maximum_displacement_angstrom=float(np.max(np.linalg.norm(aligned-oldxyz,axis=1))),source_atom_order_preserved_in_original_xyz=True,internal_distances_preserved=True,alignment_owner='matrix_smith.curvilinear_tunneling.mass_eckart_align',basis_unchanged=mol._basis==oldmol._basis))
 mf=scf.RHF(mol);mf.conv_tol=1e-10;mf.max_cycle=100;mf.chkfile=str(a.output/'rhf.chk')
 mc=mcscf.CASSCF(mf,ncas,electrons);mc.conv_tol=1e-8;mc.max_cycle_macro=60;mc.chkfile=str(a.output/'casscf.chk');mc.chk_ci=True
 if a.molecule=='pyridine':
  assert mol.groupname==oldmol.groupname=='C2v';solvers=[]
  for label in labels:
   solver=fci.solver(mol,singlet=True,symm=True);solver.wfnsym=label;solver.conv_tol=1e-10;solvers.append(solver)
  mc=mcscf.state_average_mix_(mc,solvers,[1/3]*3)
 else:
  mc.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0);mc.fcisolver.conv_tol=1e-10;mc=mcscf.state_average_(mc,[1/3]*3)
 if a.inspect_only:print('INPUT_INSPECTION_PASS',a.molecule,request['CAS'],mol.nao,flush=True);return
 scfdone=a.output/'scf_complete.json'
 if scfdone.exists():mf.__dict__.update(lib.chkfile.load(mf.chkfile,'scf'));mf.converged=True
 else:
  old=lib.chkfile.load(str(a.source_checkpoint),'scf');dm=scf.addons.project_dm_nr2nr(oldmol,np.einsum('pi,i,qi->pq',old['mo_coeff'],old['mo_occ'],old['mo_coeff']),mol)
  if Path(mf.chkfile).exists():mf.init_guess='chkfile';mf.kernel()
  else:mf.kernel(dm0=dm)
  assert mf.converged;save(scfdone,dict(energy_hartree=float(mf.e_tot),checkpoint_sha256=sha(mf.chkfile)))
 dest=a.output/'wavefunction.npz'
 if dest.exists():
  q=np.load(dest);mc.mo_coeff=q['mo_coeff'];cis=list(q['ci']);energies=q['energies'];mc.converged=True
 else:
  ncore=(mol.nelectron-electrons)//2;initial=mcscf.project_init_guess(mc,z['mo_coeff'][:,:ncore+ncas],prev_mol=oldmol);ci0=list(z['ci'])
  if Path(mc.chkfile).exists():q=lib.chkfile.load(mc.chkfile,'mcscf');initial=q['mo_coeff'];ci0=q.get('ci',ci0)
  mc.kernel(initial,ci0=ci0);assert mc.converged,'Checkpoint preserved for continuation'
  cis=list(mc.ci);energies=np.asarray(mc.fcisolver.e_states);np.savez(dest,mo_coeff=mc.mo_coeff,ci=np.asarray(cis),energies=energies)
 core=(mol.nelectron-electrons)//2;cross=z['mo_coeff'][:,core:core+ncas].T@gto.intor_cross('int1e_ovlp',oldmol,mol)@mc.mo_coeff[:,core:core+ncas]
 oldt=[sum(fci.direct_spin1.trans_rdm1s(z['ci'][0],c,ncas,(electrons//2,)*2)) for c in z['ci'][1:]];newt=[sum(fci.direct_spin1.trans_rdm1s(cis[0],c,ncas,(electrons//2,)*2)) for c in cis[1:]]
 scores=np.array([[float(abs(np.vdot(t,cross@u@cross.T))**2/(np.vdot(t,t).real*np.vdot(u,u).real)) for u in newt] for t in oldt]);order=[0]+[j+1 for j in max(itertools.permutations(range(2)),key=lambda x:sum(scores[i,x[i]] for i in range(2)))];assert min(scores[i,j-1] for i,j in enumerate(order[1:]))>.1
 if a.molecule=='pyridine':assert order==[0,1,2]
 records=[];occupation=[];proof=[]
 for i,label in enumerate(labels):
  j=order[i];folder=a.output/label;folder.mkdir(exist_ok=True);ref=mcscf.CASSCF(mf,ncas,electrons);ref.mo_coeff=mc.mo_coeff.copy();ref.ci=cis[j];ref.e_tot=float(energies[j]);h1,ec=ref.get_h1eff();h2=ref.get_h2eff();ref.e_cas=ref.e_tot-ec;ref.converged=True
  spin=float(fci.spin_op.spin_square(ref.ci,ncas,ref.nelecas)[0]);assert abs(spin)<1e-7
  replay=float(fci.direct_spin1.energy(h1,h2,ref.ci,ncas,ref.nelecas)+ec);assert abs(replay-ref.e_tot)<1e-8
  occupation.append(indices(fci.direct_spin1.make_rdm1s(ref.ci,ncas,ref.nelecas),core=core)['I_ND']);proof.append(dict(spin_square=spin,CI_energy_replay_error_hartree=replay-ref.e_tot))
  done=folder/'result.json'
  if done.exists():rec=json.loads(done.read_text());assert rec['wavefunction_sha256']==sha(dest)
  else:rec=evaluate(mf,ref,folder);rec.update(converged=True,wavefunction_sha256=sha(dest));save(done,rec)
  records.append(rec);print('STATE_COMPLETE',label,flush=True)
 D=float(np.mean(occupation));c=coefficients(D);values=np.array([state_energy(r,D) for r in records]);control=np.array([.25*r['energies_hartree']['CASSCF']+.75*r['energies_hartree']['tPBE'] for r in records]);assert sha(wave)==source_hash
 save(a.output/'result.json',dict(status='PASS',host=platform.node(),request=request,indices=occupation,descriptor=D,coefficients=c,physical_root_order=order,transition_density_assignment_scores=scores.tolist(),proof=proof,energies_hartree=values.tolist(),excitation_ev=((values[1:]-values[0])*EV).tolist(),tPBE0_excitation_ev=((control[1:]-control[0])*EV).tolist(),source_wavefunction_unchanged=True,wavefunction_sha256=sha(dest)));print('PCS2_COMPLETE',a.molecule,((values[1:]-values[0])*EV).tolist(),flush=True)
if __name__=='__main__':main()
