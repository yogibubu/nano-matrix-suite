"""Verify the requested molecular-only benchmark on pi-star virtual spaces.

Fresh CI densities/spins, native energy replay, transition character and
independent channel algebra; N2 uses one mean over all three physical roots.
"""
import argparse,json,platform,subprocess
from pathlib import Path
import numpy as np
from pyscf import lib,fci,scf,mcscf
from natural_static_measure import indices
from pbe_family_bridge import coefficients,SCALE,POWER
from run_ee27_extension import CASES,sha
from verify_ee27_extension import nto_character
EV=27.211386245988


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('previous',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
 lib.num_threads(8);previous=json.loads(a.previous.read_text());cases={};rows=[];proofs={};export={}
 names=['H2CO','N2','pyrazine','pyridazne','pyrimidine','acetaldehyde','acetone','napthalene']
 for name in names:
  if name=='N2':
   packets=[a.root/'pi_virtual_cas'/('N2_'+s) for s in ['Ag','Au','B2g']];chk=a.root/'molecular_excitation_pilot/N2/rhf.chk'
  else:
   packets=[a.root/('ee27_extension' if name=='napthalene' else 'pi_virtual_cas')/name]
   chk=a.root/('molecular_excitation_pilot/H2CO/rhf.chk' if name=='H2CO' else 'ee27_extension/'+name+'/rhf.chk')
  mol=lib.chkfile.load_mol(str(chk));mf=scf.RHF(mol);mf.__dict__.update(lib.chkfile.load(str(chk),'scf'))
  records=[];ds=[];labels=[];spins=[];replays=[];cis_all=[];source=[]
  for folder in packets:
   raw=json.loads((folder/'raw_result.json').read_text());assert raw['status']=='REFERENCE_COMPLETE'
   ncas=raw['request']['ncas'];nelec=raw['request']['nelecas'];wave=folder/'wavefunction.npz';z=np.load(wave)
   if 'wavefunction_sha256' in raw:assert raw['wavefunction_sha256']==sha(wave)
   else:assert raw['wavefunction_fingerprints'][str(wave)]==sha(wave)
   cis=z['ci'];np.testing.assert_allclose(np.einsum('iab,jab->ij',cis,cis),np.eye(len(cis)),atol=1e-8,rtol=0)
   ref=mcscf.CASSCF(mf,ncas,nelec);h1,ec=ref.get_h1eff(z['mo_coeff']);h2=ref.get_h2eff(z['mo_coeff'])
   for i,label in enumerate(raw['labels']):
    rec=json.loads((folder/label/'result.json').read_text());assert rec['converged'];records.append(rec);labels.append(label);cis_all.append(cis[i])
    d=indices(fci.direct_spin1.make_rdm1s(cis[i],ncas,(nelec//2,)*2),core=(mol.nelectron-nelec)//2)['I_ND'];ds.append(d)
    np.testing.assert_allclose(d,raw['indices'][i],atol=1e-10,rtol=0)
    spin=float(fci.spin_op.spin_square(cis[i],ncas,(nelec//2,)*2)[0]);spins.append(spin);assert abs(spin)<1e-7
    err=float(fci.direct_spin1.energy(h1,h2,cis[i],ncas,(nelec//2,)*2)+ec-rec['energies_hartree']['CASSCF']);replays.append(err);assert abs(err)<1e-8
    export[name+'/'+label]=rec
   if 'reduction' in raw:assert raw['reduction']['full_space_rotation_energy_error_hartree']<1e-8
   source.append(dict(raw_sha256=sha(folder/'raw_result.json'),wavefunction_sha256=sha(wave),request=raw['request'],reduction=raw.get('reduction')))
  coeff=coefficients(float(np.mean(ds)));x=coeff['chi'];b=coeff['CAS_antiparallel'];ener=[];control=[]
  for rec in records:
   e=rec['energies_hartree'];ener.append(.2*e['CASSCF']+.8*e['tPBE']+(b-.2)*rec['Kos']+(.2-.2*x)*rec['Css']+(.2-b*x)*rec['Cos']);control.append(.25*e['CASSCF']+.75*e['tPBE'])
  key='molecular/'+name
  cases[key]=dict(states=[dict(key=key+'/'+label,index=d,energy_hartree=e,tPBE0_hartree=c) for label,d,e,c in zip(labels,ds,ener,control)],weights=[1/len(ds)]*len(ds),descriptor=float(np.mean(ds)),coefficients=coeff,operator_hartree=np.diag(ener).tolist(),tPBE0_operator_hartree=np.diag(control).tolist(),CAS=[nelec,ncas])
  if name in ['N2','H2CO']:
   targets=[r for r in previous['rows'] if r['lower'].startswith(key+'/')];assignments=[]
   selected=[(labels.index(r['upper'].rsplit('/',1)[1]),r['reference_ev'],r['id']) for r in targets]
  else:
   assignments=nto_character(mol,z['mo_coeff'],np.asarray(cis_all),ncas,nelec);target=CASES[name][3];character=CASES[name][4]
   matched=[r['root'] for r in assignments if r['character']==character];assert matched,(name,assignments)
   selected=[(min(matched),target,name)]
  for j,target,identifier in selected:
   model=(ener[j]-ener[0])*EV;tp=(control[j]-control[0])*EV
   rows.append(dict(id=identifier,lower=key+'/'+labels[0],upper=key+'/'+labels[j],weight=1.,reference_ev=target,model_ev=model,tPBE0_ev=tp,model_error_ev=model-target,tPBE0_error_ev=tp-target))
  proofs[name]=dict(sources=source,spin_square=spins,native_energy_errors_hartree=replays,assignments=assignments)
  print('VERIFIED',name,'CAS',nelec,ncas,flush=True)
 stats={k:dict(MAE_ev=float(np.mean([abs(r[k]-r['reference_ev']) for r in rows])),n=len(rows)) for k in ['model_ev','tPBE0_ev']}
 out=dict(status='PASS',host=platform.node(),request=dict(driver_sha256=sha(__file__),coefficient_owner_sha256=sha(coefficients.__code__.co_filename),mixing_law='b=1/(5-2*chi)',hybrid_source_sha256=previous['request']['hybrid_source_sha256'],scale=SCALE,power=POWER,parameter_fitting=False,metric='MAE'),cases=cases,rows=rows,proofs=proofs,statistics=dict(molecules=stats),hybrid_DeltaHf298=previous['hybrid_DeltaHf298'],state_records=export)
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'molecular_validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(stats),flush=True)


if __name__=='__main__':main()
