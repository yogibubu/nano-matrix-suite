"""Independent native pair-density evaluation of the approved rational law."""
import argparse,hashlib,json,platform,subprocess
from pathlib import Path
import numpy as np
from pyscf import lib,mcpdft,scf
from pyscf.mcpdft import otfnal
from pbe_family_bridge import coefficients


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14';lib.num_threads(8)
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();r=json.loads(a.input.read_text());out={}
 for name in ['indole','pyridine']:
  source=Path('/Users/vincenzobarone/Compute/indole-mcpdft-20261223/mc25_basis_active/junccpvtz') if name=='indole' else a.root/'pyridine_sa3_cas87'
  chk=source/'rhf.chk' if name=='indole' else a.root/'pyridine_sa3_reference/rhf.chk';wave=source/'wavefunction.npz';before=sha(wave);data=np.load(wave);cas,nelec=(9,10) if name=='indole' else (7,8)
  mf=scf.RHF(lib.chkfile.load_mol(str(chk)));mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;app=r['applications'][name];c=coefficients(app['descriptor']);fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=c['PBE_antiparallel']);energies=[];errors=[]
  for i,rec in enumerate(app['records']):
   model=mcpdft.CASSCF(mf,fnal,cas,nelec,grids_level=4);model.mo_coeff=data['mo_coeff'].copy();model.ci=data['ci'][i].copy();model.e_mcscf=float(data['energies'][i]);model.e_cas=model.e_mcscf-model.get_h1eff()[1];model.converged=True;model.compute_pdft_energy_(dump_chk=False)
   energy=float(model.e_tot)+(c['CAS_antiparallel']-.2)*(rec['Kos']+c['chi']*rec['Css']);error=abs(energy-app['operator_hartree'][i][i]);assert error<1e-8;energies.append(energy);errors.append(error)
  assert sha(wave)==before;out[name]=dict(energies_hartree=energies,errors_hartree=errors,wavefunction_sha256=before,coefficients=c)
 result=dict(status='PASS',host=platform.node(),request=dict(driver_sha256=sha(__file__),source_sha256=sha(a.input),coefficient_owner_sha256=sha(coefficients.__code__.co_filename),orbital_optimization=False),systems=out)
 a.output.mkdir(exist_ok=True,parents=True);(a.output/'rational_native_verification.json').write_text(json.dumps(result,indent=2)+'\n');print('NATIVE RATIONAL VERIFICATION PASS',max(max(x['errors_hartree']) for x in out.values()),flush=True)


if __name__=='__main__':main()
