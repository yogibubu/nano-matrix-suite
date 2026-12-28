"""Independent native-functional verification of the user-selected CAS(8,7)."""
import argparse,json,platform,subprocess
from pathlib import Path
import numpy as np
from pyscf import fci,lib,mcpdft,scf
from pyscf.mcpdft import otfnal
from fit_static_occupation_law import read,sha,EV
from natural_static_measure import indices
from reference_spectral_mc import RootReference,product_operator
from pbe_family_bridge import base_and_channels


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('parent',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    result=read(args.source/'result.json');assert result['status']=='PASS'
    wave=args.source/'wavefunction.npz';before=sha(wave);assert before==result['wavefunction_sha256'];data=np.load(wave)
    records=[read(args.source/s/'result.json') for s in ['A1','B1','B2']]
    fresh=[indices(fci.direct_spin1.make_rdm1s(ci,7,(4,4)),core=17)['I_ND'] for ci in data['ci']]
    np.testing.assert_allclose(fresh,result['indices'],rtol=0,atol=1e-12)
    mf=scf.RHF(lib.chkfile.load_mol(str(args.parent/'rhf.chk')));mf.__dict__.update(lib.chkfile.load(str(args.parent/'rhf.chk'),'scf'));mf.converged=True
    c=result['coefficients'];fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=c['PBE_antiparallel'])
    native=[];errors=[]
    for i,record in enumerate(records):
        model=mcpdft.CASSCF(mf,fnal,7,8,grids_level=4);model.mo_coeff=data['mo_coeff'].copy();model.ci=data['ci'][i].copy()
        model.e_mcscf=float(data['energies'][i]);model.e_cas=model.e_mcscf-model.get_h1eff()[1];model.converged=True
        model.compute_pdft_energy_(dump_chk=False)
        energy=float(model.e_tot)+(c['CAS_antiparallel']-.2)*(record['Kos']+c['chi']*record['Css'])
        errors.append(abs(energy-result['operator_hartree'][i][i]));native.append(energy);assert errors[-1]<1e-8
    parts=np.array([base_and_channels(r) for r in records]);projectors=np.array([np.diag(np.eye(3)[i]) for i in range(3)])
    ref=RootReference(np.diag(data['energies']),projectors,np.array(fresh),*(np.diag(parts[:,i]) for i in range(4)))
    h,d,coeff=ref.operator([1/3]*3);np.testing.assert_allclose(h,result['operator_hartree'],rtol=0,atol=1e-10)
    assert np.max(abs(product_operator([ref])['counterterm']))<1e-12
    rng=np.random.default_rng(20261224);q,_=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
    hr=ref.in_basis(q).operator([1/3]*3)[0];cov=float(np.max(abs(hr-q.conj().T@h@q)));assert cov<1e-10
    base,kos,css,cos=parts.T;chi=c['chi'];b0=c['CAS_antiparallel'];gap=result['separation_ev']['model']
    slope=float((kos[2]-kos[1]-chi*(cos[2]-cos[1]))*EV);required=b0+(.19-gap)/slope
    adjusted=base+required*kos-.2*chi*css-required*chi*cos
    diagnostic=dict(target_gap_ev=.19,fixed_chi=chi,current_b=b0,slope_ev_per_unit_b=slope,required_b=float(required),
                    n_pi_ev=float((adjusted[1]-adjusted[0])*EV),pi_pi_ev=float((adjusted[2]-adjusted[0])*EV),adopted=False)
    assert sha(wave)==before
    output=dict(status='PASS',host=platform.node(),request=dict(driver_sha256=sha(Path(__file__)),source_sha256=sha(args.source/'result.json'),
                wavefunction_sha256=before,parent_wavefunction_sha256=sha(args.parent/'wavefunction.npz'),parameter_fitting=False,scale=.67,power=6),
                native_weighted_energies_hartree=native,native_errors_hartree=errors,operator_covariance_error_hartree=cov,
                coefficients=coeff,gap_response_diagnostic=diagnostic)
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
