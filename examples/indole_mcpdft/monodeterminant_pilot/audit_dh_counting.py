"""Read-only coefficient/energy audit, including unrestricted MP2 normalization."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import ao2mo,lib
from run_g2_subset import sha,HA_KCAL


def main():
    p=argparse.ArgumentParser();p.add_argument('benchmark',type=Path);p.add_argument('controls',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    files=[args.benchmark/'dh_20_36_3f12/result.json',args.controls/'dh20_30.json',args.benchmark/'standard_pbe0_dh_control/result.json']
    old,new,standard=[json.loads(path.read_text()) for path in files]
    errors=[]
    for name,p in old['points'].items():
        base=p['PBE20_energy_hartree']
        weighted=base-.2*p['PBE_ss']-.36*p['PBE_os']
        e36=weighted+.2*p['MP2_ss']+.36*p['MP2_os']
        e30=base-.2*p['PBE_ss']-.3*p['PBE_os']+.2*p['MP2_ss']+.3*p['MP2_os']
        errors.extend([abs(weighted-p['weighted_DFT_energy_hartree']),abs(e36-p['energy_hartree']),abs(e30-new['energies_hartree'][name])])
    for p in standard['points'].values():errors.append(abs(p['energy_hartree']-p['SCF_energy_hartree']-.125*(p['MP2_ss']+p['MP2_os'])))
    assert max(errors)<1e-10
    # Explicit UMP2 spin-orbital contractions. ab enters once; aa and bb
    # each carry 1/2*(direct-exchange), with no additional spin degeneracy.
    checks=[]
    for name in ['N','O2']:
        chk=args.benchmark/'g2_1_3f12_extended'/name/'PBE20_C100/scf.chk'
        assert sha(chk)==old['points'][name]['source_checkpoint_sha256']
        mol=lib.chkfile.load_mol(str(chk));stored=lib.chkfile.load(str(chk),'scf')
        coeff=stored['mo_coeff'];energy=stored['mo_energy'];occupation=stored['mo_occ']
        occupied=[occupation[s]>0 for s in [0,1]]
        co=[coeff[s][:,occupied[s]] for s in [0,1]];cv=[coeff[s][:,~occupied[s]] for s in [0,1]]
        eo=[energy[s][occupied[s]] for s in [0,1]];ev=[energy[s][~occupied[s]] for s in [0,1]]
        same=opposite=0.
        for s,t in [(0,0),(1,1),(0,1)]:
            if not len(eo[s]) or not len(eo[t]):continue
            eri=ao2mo.general(mol,(co[s],cv[s],co[t],cv[t]),compact=False).reshape(len(eo[s]),len(ev[s]),len(eo[t]),len(ev[t]))
            denominator=eo[s][:,None,None,None]+eo[t][None,None,:,None]-ev[s][None,:,None,None]-ev[t][None,None,None,:]
            amplitude=eri/denominator
            direct=float(np.einsum('iajb,iajb->',eri,amplitude))
            if s==t:same+=.5*(direct-float(np.einsum('iajb,ibja->',amplitude,eri)))
            else:opposite=direct
        point=old['points'][name]
        np.testing.assert_allclose([same,opposite],[point['MP2_ss'],point['MP2_os']],rtol=0,atol=1e-9)
        checks.append(dict(species=name,independent_ss=same,independent_os=opposite,
                           max_error_hartree=max(abs(same-point['MP2_ss']),abs(opposite-point['MP2_os']))))
        assert sha(chk)==point['source_checkpoint_sha256']
    ledger={}
    for name in ['N','N2']:
        p=old['points'][name]
        ledger[name]=dict(PBE20_base=p['PBE20_energy_hartree'],remove_PBE_ss=-.2*p['PBE_ss'],remove_PBE_os=-.3*p['PBE_os'],
                         add_MP2_ss=.2*p['MP2_ss'],add_MP2_os=.3*p['MP2_os'],DH20_30=new['energies_hartree'][name])
        np.testing.assert_allclose(sum(v for k,v in ledger[name].items() if k!='DH20_30'),ledger[name]['DH20_30'],rtol=0,atol=1e-10)
    correction={term:(2*ledger['N'][term]-ledger['N2'][term])*HA_KCAL for term in ['remove_PBE_ss','remove_PBE_os','add_MP2_ss','add_MP2_os']}
    coeffs={'standard_PBE0_DH':dict(HF_x=.5,PBE_x=.5,PBE_ss=.875,PBE_os=.875,MP2_ss=.125,MP2_os=.125),
            'ours20_30':dict(HF_x=.2,PBE_x=.8,PBE_ss=.8,PBE_os=.7,MP2_ss=.2,MP2_os=.3),
            'ours20_36':dict(HF_x=.2,PBE_x=.8,PBE_ss=.8,PBE_os=.64,MP2_ss=.2,MP2_os=.36)}
    for c in coeffs.values():
        np.testing.assert_allclose([c['HF_x']+c['PBE_x'],c['PBE_ss']+c['MP2_ss'],c['PBE_os']+c['MP2_os']],1,rtol=0,atol=1e-14)
    result=dict(status='PASS',driver_sha256=sha(Path(__file__)),host=platform.node(),source_sha256={str(f):sha(f) for f in files},coefficients=coeffs,
                max_total_reassembly_error_hartree=max(errors),unrestricted_spin_normalization_checks=checks,N2_ledger_hartree=ledger,
                N2_atomization_correction_kcal_mol=correction,
                N2_raw_MP2_comparison={label:{k:p[k] for k in ['MP2_ss','MP2_os']} for label,p in [('PBE20_orbitals',old['points']['N2']),('standard50_orbitals',standard['points']['N2'])]},
                conclusion='No duplicated DFA, HF or MP2 total in the executed assembly; MP2 correlation spin terms enter once. Complements sum to one per channel. This is bookkeeping consistency, not a proof of absence of approximate correlation overlap or optimal coefficients.')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
