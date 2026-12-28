"""Independent root/character, density and energy verification of EE27 cases."""
import argparse,json,platform,subprocess
from pathlib import Path
import numpy as np
from pyscf import fci,gto,lib
from natural_static_measure import indices
from pbe_family_bridge import coefficients
from run_ee27_extension import CASES,sha

EV=27.211386245988


def nto_character(mol,mo,cis,ncas,nelec):
    ncore=(mol.nelectron-nelec)//2;active=mo[:,ncore:ncore+ncas]
    heavy=mol.atom_coords()[np.array(mol.atom_charges())>1];center=heavy.mean(axis=0)
    _,_,vectors=np.linalg.svd(heavy-center);normal=vectors[-1]
    assert np.max(abs((heavy-center)@normal))<1e-5
    rng=np.random.default_rng(20261224)
    points=np.vstack([heavy+rng.normal(size=heavy.shape)*1.1 for _ in range(12)])
    reflected=points-2*np.outer((points-center)@normal,normal)
    ao1=mol.eval_gto('GTOval_sph',points)@active
    ao2=mol.eval_gto('GTOval_sph',reflected)@active
    def odd_fraction(vector):
        a,b=ao1@vector,ao2@vector
        return float(np.sum(abs(a-b)**2)/(2*(np.sum(abs(a)**2)+np.sum(abs(b)**2))))
    rows=[]
    for i,ci in enumerate(cis[1:],1):
        t=sum(fci.direct_spin1.trans_rdm1s(cis[0],ci,ncas,(nelec//2,)*2))
        u,s,vh=np.linalg.svd(t);weights=s*s/np.sum(s*s)
        hole=odd_fraction(vh[0]);particle=odd_fraction(u[:,0])
        char='n_pi_star' if hole<.15 and particle>.85 else 'pi_pi_star' if hole>.85 and particle>.85 else 'other'
        rows.append(dict(root=i,character=char,leading_hole_odd_fraction=hole,
                         leading_particle_odd_fraction=particle,normalized_NTO_weights=weights.tolist()))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(exist_ok=True,parents=True)
    rows=[];details={};pending=[];fingerprints={}
    for name,(ncas,nelec,nroots,target,character) in CASES.items():
        if name=='cyclopent':continue  # explicitly excluded by user
        parent=args.root/'ee27_extension'/name;raw=parent/'raw_result.json'
        if not raw.exists():pending.append(name);continue
        result=json.loads(raw.read_text());assert result['status']=='REFERENCE_COMPLETE'
        mol=lib.chkfile.load_mol(str(parent/'rhf.chk'));ds=[];records=[]
        if name=='cyclopent':
            assert mol.groupname=='C2v';waves=[parent/s/'wavefunction.npz' for s in result['labels']]
            cis=[np.load(w)['ci'] for w in waves];assignments=[dict(root=1,character=character,spatial_irrep='B2',method='Qualified symmetry-restricted singlet CI')];selected=1
        else:
            waves=[parent/'wavefunction.npz'];data=np.load(waves[0]);cis=data['ci']
            assignments=nto_character(mol,data['mo_coeff'],cis,ncas,nelec)
            matched=[r['root'] for r in assignments if r['character']==character]
            assert matched,(name,assignments)
            selected=min(matched)  # lowest matching reference root, before target comparison
            np.testing.assert_allclose(np.einsum('iab,jab->ij',cis,cis),np.eye(nroots),atol=1e-9,rtol=0)
        for i,label in enumerate(result['labels']):
            record=json.loads((parent/label/'result.json').read_text());assert record['converged'];records.append(record)
            ds.append(indices(fci.direct_spin1.make_rdm1s(cis[i],ncas,(nelec//2,)*2),core=(mol.nelectron-nelec)//2)['I_ND'])
            assert record['spin_square']<1e-7
        np.testing.assert_allclose(ds,result['indices'],atol=1e-10,rtol=0)
        common=coefficients(float(np.mean(ds)));assert common==result['coefficients']
        independently=[];control=[]
        for record in records:
            e=record['energies_hartree'];x=common['chi'];b=common['CAS_antiparallel']
            value=.2*e['CASSCF']+.8*e['tPBE']+(b-.2)*record['Kos']+(.2-.2*x)*record['Css']+(.2-b*x)*record['Cos']
            independently.append(value);control.append(.25*e['CASSCF']+.75*e['tPBE'])
        matrix=np.asarray(result['operator_hartree']);np.testing.assert_allclose(np.diag(matrix),independently,atol=1e-10,rtol=0)
        np.testing.assert_allclose(control,result['tPBE0_energies_hartree'],atol=1e-10,rtol=0)
        value=(independently[selected]-independently[0])*EV;baseline=(control[selected]-control[0])*EV
        row=dict(species=name,root=selected,character=character,reference_ev=target,model_ev=value,tPBE0_ev=baseline,
                 model_error_ev=value-target,tPBE0_error_ev=baseline-target,weight=1.)
        rows.append(row);details[name]=dict(assignments=assignments,selected_reference_root=selected,indices=ds,
                 common_coefficients=common,raw_sha256=sha(raw),request=result['request'])
        for wave in waves:
            digest=sha(wave);assert result['wavefunction_fingerprints'][str(wave)]==digest;fingerprints[str(wave)]=digest
        (parent/'verification.json').write_text(json.dumps(dict(status='PASS',row=row,details=details[name]),indent=2)+'\n')
    mae=lambda key:float(np.mean([abs(r[key]-r['reference_ev']) for r in rows])) if rows else None
    output=dict(status='PASS' if not pending else 'PARTIAL',host=platform.node(),request=dict(driver_sha256=sha(Path(__file__)),
                parameter_fitting=False,selection='Six user-selected molecular singlet benchmark transitions; cyclopentadiene excluded; lowest character-matched physical reference root.'),
                rows=rows,details=details,pending=pending,source_wavefunction_fingerprints=fingerprints,
                statistics=dict(n=len(rows),model_MAE_ev=mae('model_ev'),tPBE0_MAE_ev=mae('tPBE0_ev')),
                scope='New molecular cases only; source S5 rounded reference values; jun versus source jul and contextual target geometry differences retained.')
    (args.output/'verification.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(dict(status=output['status'],rows=rows,pending=pending,statistics=output['statistics']),indent=2),flush=True)


if __name__=='__main__':main()
