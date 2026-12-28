"""Independent pyridine energy check and matched ORCA excitation verification.

Assignments use transition-dipole directions relative to the physical CAS
states, one-to-one over four roots, with lowest-energy resolution of ties.
These cosines are not CI-overlap populations. CIS(D) scaling is checked
against printed unscaled same-spin T/U contributions (hartree).
"""
import argparse,itertools,json,platform,re,subprocess
from pathlib import Path
import numpy as np
from pyscf import fci,gto,lib,mcpdft,scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import otfnal
from fit_static_occupation_law import read,sha,EV


def spectrum(text):
    tail=text.split('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')[-1]
    result=[]
    for line in tail.splitlines():
        fields=line.split()
        if len(fields)>=11 and fields[1]=='->' and fields[0].startswith('0-'):
            result.append(dict(root=int(fields[2].split('-')[0]),energy_ev=float(fields[3]),
                               oscillator_strength=float(fields[6]),dipole=list(map(float,fields[8:11]))))
        elif result:break
    assert len(result)==4
    return result


def reference_dipoles(mol,wave,ncas,nelec,labels):
    data=np.load(wave);ncore=(mol.nelectron-sum(nelec))//2
    active=data['mo_coeff'][:,ncore:ncore+ncas]
    integrals=np.einsum('pi,xpq,qj->xij',active,mol.intor('int1e_r',comp=3),active,optimize=True)
    values={}
    for i,label in enumerate(labels,1):
        t=sum(fci.direct_spin1.trans_rdm1s(data['ci'][0],data['ci'][i],ncas,nelec))
        values[label]=-np.einsum('xij,ij->x',integrals,t)
    return values


def assign(roots,reference):
    labels=list(reference);scores=np.zeros((len(labels),len(roots)))
    for i,label in enumerate(labels):
        x=reference[label];x=x/np.linalg.norm(x)
        for j,r in enumerate(roots):
            y=np.array(r['dipole']);norm=np.linalg.norm(y)
            scores[i,j]=abs(x@y/norm)**2 if norm>1e-8 else 0.
    candidates=[]
    for order in itertools.permutations(range(len(roots)),len(labels)):
        score=sum(scores[i,j] for i,j in enumerate(order))
        candidates.append((score,sum(roots[j]['energy_ev'] for j in order),order))
    best=max(x[0] for x in candidates)
    order=min((x for x in candidates if best-x[0]<1e-6),key=lambda x:x[1])[2]
    return {label:dict(roots[j],reference_dipole_cosine=float(np.sqrt(scores[i,j]))) for i,(label,j) in enumerate(zip(labels,order))}


def main():
    p=argparse.ArgumentParser()
    for arg in ['root','indole','basis','output']:p.add_argument(arg,type=Path)
    args=p.parse_args();assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    pyr=args.root/'pyridine_sa3_cas87';pyrresult=read(pyr/'result.json');assert pyrresult['status']=='PASS'
    wave=pyr/'wavefunction.npz';before=sha(wave);assert before==pyrresult['wavefunction_sha256']
    mol=lib.chkfile.load_mol(str(args.root/'pyridine_sa3_reference/rhf.chk'))
    verified=read(args.root/'pyridine_cas87_verification/result.json')
    assert verified['status']=='PASS' and verified['request']['wavefunction_sha256']==before
    assert verified['request']['source_sha256']==sha(pyr/'result.json')
    errors=verified['native_errors_hartree'];assert max(errors)<1e-8
    imol=lib.chkfile.load_mol(str(args.indole/'mc25_basis_active/junccpvtz/rhf.chk'))
    refs={'indole':reference_dipoles(imol,args.indole/'mc25_basis_active/junccpvtz/wavefunction.npz',9,(5,5),['Lb','La']),
          'pyridine':reference_dipoles(mol,wave,7,(4,4),['n_pi_star','pi_pi_star'])}
    files={};results={}
    for species in ['indole','pyridine']:
        results[species]={}
        for method in ['TDA20','TDA33_CISD_SS33']:
            folder=args.root/'tda_comparisons'/species/method;log=folder/'calculation.out';text=log.read_text()
            assert 'ORCA TERMINATED NORMALLY' in text and '*** DAVIDSON DONE ***' in text
            davidson_residual=float(re.findall(r'Maximum residual norm\s*:\s*([0-9.eE+-]+)',text)[-1])
            residual_tolerance=float(re.search(r'Convergence tolerance for the residual\s*\.*\s*([0-9.eE+-]+)',text)[1])
            assert davidson_residual<=residual_tolerance,(species,method,davidson_residual,residual_tolerance)
            request=read(folder/'request.json')
            assert sha(folder/'calculation.inp')==request['input_sha256']
            expected_dimension=imol.nao_nr() if species=='indole' else mol.nao_nr()
            dimension=int(re.search(r'Basis Dimension\s+Dim\s+\.*\s*(\d+)',text)[1]);assert dimension==expected_dimension
            roots=spectrum(text);assigned=assign(roots,refs[species]);corrections=[]
            if method!='TDA20':
                assert re.search(r'CTss\s+CTos\s+CUss\s+CUos\s+0\.3300\s+0\.0000\s+0\.3300\s+0\.0000',text)
                scaled=text.split('Contributions to the SCS/SOS-CIS(D) correction(s) (in eV)')[1].split('Unscaled components')[0]
                totals={int(x[0]):float(x[3]) for line in scaled.splitlines() if (x:=line.split()) and len(x)>5 and x[0].isdigit()}
                for line in text.splitlines():
                    x=line.split()
                    if len(x)==12 and x[0]=='scs':
                        index=int(x[1]);tss,tos,uss,uos=map(float,x[-4:]);predicted=.33*(tss+uss)*EV
                        # Native tables print totals to .001 eV and components
                        # to 1e-5 hartree; this bound follows those precisions.
                        residual=abs(predicted-totals[index]);assert residual<7e-4
                        corrections.append(dict(root=index+1,Tss_hartree=tss,Uss_hartree=uss,reconstructed_correction_ev=predicted,
                                                printed_correction_ev=totals[index],rounding_residual_ev=residual))
                assert len(corrections)==4
            results[species][method]=dict(roots=roots,assignments=assigned,CISD_scaling_checks=corrections,
                                          basis_dimension=dimension,parent_PBE_correlation=request['parent_PBE_correlation'],
                                          final_Davidson_residual=davidson_residual,Davidson_tolerance=residual_tolerance)
            files[str(log)]=sha(log);files[str(folder/'calculation.inp')]=sha(folder/'calculation.inp')
    assert sha(wave)==before
    output=dict(status='PASS',host=platform.node(),request=dict(driver_sha256=sha(Path(__file__)),basis_sha256=sha(args.basis),
                pyridine_reference_sha256=sha(pyr/'result.json'),pyridine_wavefunction_sha256=before),
                pyridine_independent_native_errors_hartree=errors,reference_dipoles={s:{k:v.tolist() for k,v in d.items()} for s,d in refs.items()},
                results=results,source_fingerprints=files,
                assignment_convention='One-to-one transition-dipole-direction matching to CAS reference; cosines are not wavefunction populations.',
                excited_DH_definition='TDA on HF33/full-PBE-correlation generator plus CTss=CUss=.33, CTos=CUos=0 CIS(D); no added ground-state MP2 shift.')
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
