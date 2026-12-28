"""Matched MAE verification of the fixed reference-spectral MC model.

Run only on verified Mac Studio. Reuses preserved CASSCF states, native
tPBE/tPBE0 energies and the unchanged .67/sixth-power executable owner.
Also reconstructs DeltaH_f from the completed 55-case hybrid benchmark.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import numpy as np
from pyscf import fci,lib
from fit_static_occupation_law import read,sha,EV
from natural_static_measure import indices
from reference_spectral_mc import RootReference,product_operator
import reference_spectral_mc as model
import pbe_family_bridge as bridge


def mae(rows,key):
    weight=sum(r['weight'] for r in rows)
    return dict(n=len(rows),weight_sum=weight,MAE_ev=sum(r['weight']*abs(r[key]-r['reference_ev']) for r in rows)/weight)


def main():
    p=argparse.ArgumentParser()
    for arg in ['root','hybrid','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    root=args.root;occpath=root/'molecular_reference_spectral_input/occupations.json';occ=read(occpath)
    selectionpath=root/'molecular_reference_spectral_input/selection.json'
    # Only the pre-existing matched transition selection is reused; no fitted law.
    selection=read(selectionpath)['rows'];assert len(selection)==3
    assert {r['group'] for r in selection}=={'N2','H2CO'}
    previous=read(root/'reference_benchmark_parent_replay/result.json');assert previous['status']=='PASS'
    old=read(root/'reference_spectral_bridge_replay/result.json');assert old['status']=='PASS'
    assert sha(Path(bridge.__file__))==previous['request']['bridge_owner_sha256']
    group_names=sorted({r['lower'].rsplit('/',1)[0] for r in selection})
    rng=np.random.default_rng(20261223);cases={};checks=[];energies={};baseline={};fingerprints={}
    for group in group_names:
        items=[(k,s) for k,s in occ['states'].items() if k.rsplit('/',1)[0]==group]
        descriptors=[];parts=[];reference_energies=[];t25=[];native_records=[]
        for key,s in items:
            family,*rest=key.split('/')
            assert family=='molecular'
            folder=root/'molecular_excitation_pilot'/Path(*rest)
            statepath=folder/'result.json';record=read(statepath);assert record['converged']
            if 'shared_SA_wavefunction_sha256' in record:
                wave=folder.parent/'SA2/wavefunction.npz';data=np.load(wave)
                ci=data['ci'][0 if folder.name=='A1' else 1]
                expected=record['shared_SA_wavefunction_sha256']
            else:
                wave=folder/'wavefunction.npz';data=np.load(wave);ci=data['ci'];expected=record['wavefunction_sha256']
            assert sha(wave)==expected==s['wavefunction_sha256']
            dm=fci.direct_spin1.make_rdm1s(ci,record['ncas'],tuple(record['nelecas']))
            descriptor=indices(dm,core=s['core'])['I_ND'];descriptors.append(descriptor)
            np.testing.assert_allclose(descriptor,s['descriptor']['I_ND'],rtol=0,atol=1e-10)
            es=record['energies_hartree'];native_records.append(record)
            # Independent reconstruction from native tPBE and CASSCF, not the
            # stored average20 result used by the executable bridge.
            average20=.20*es['CASSCF']+.80*es['tPBE']
            np.testing.assert_allclose(average20,es['average20'],rtol=0,atol=1e-10)
            np.testing.assert_allclose(.25*es['CASSCF']+.75*es['tPBE'],es['tPBE0'],rtol=0,atol=1e-10)
            parts.append(bridge.base_and_channels(record));reference_energies.append(es['CASSCF']);t25.append(es['tPBE0'])
            fingerprints[str(statepath)]=sha(statepath);fingerprints[str(wave)]=expected
        n=len(items);parts=np.asarray(parts);projectors=np.array([np.diag(np.eye(n)[i]) for i in range(n)])
        ref=RootReference(np.diag(reference_energies),projectors,np.array(descriptors),*(np.diag(parts[:,i]) for i in range(4)))
        h,d,c=ref.operator(np.full(n,1/n));t25_h=np.diag(t25)
        one=product_operator([ref]);assert np.max(abs(one['counterterm']))<1e-12
        evals,evecs=np.linalg.eigh(h);np.testing.assert_allclose(h@evecs,evecs*evals,rtol=0,atol=1e-10)
        q,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
        transported=ref.in_basis(q).operator(np.full(n,1/n))[0]
        covariance=float(np.max(abs(transported-q.conj().T@h@q)));assert covariance<1e-10
        independent_errors=[];states=[]
        for i,((key,s),record) in enumerate(zip(items,native_records)):
            es=record['energies_hartree'];chi,b=c['chi'],c['CAS_antiparallel']
            independent=.20*es['CASSCF']+.80*es['tPBE']+(b-.20)*record['Kos']
            independent+=(.20-.20*chi)*record['Css']+(.20-b*chi)*record['Cos']
            energy=float(np.trace(projectors[i]@h).real);independent_errors.append(abs(energy-independent))
            np.testing.assert_allclose(energy,independent,rtol=0,atol=1e-10)
            np.testing.assert_allclose(energy,old['groups'][group]['states'][i]['energy_hartree'],rtol=0,atol=1e-10)
            energies[key]=energy;baseline[key]=float(np.trace(projectors[i]@t25_h))
            states.append(dict(key=key,index=descriptors[i],energy_hartree=energy,tPBE0_hartree=baseline[key]))
        cases[group]=dict(states=states,weights=[1/n]*n,descriptor=d,coefficients=c,operator_hartree=h.real.tolist(),tPBE0_operator_hartree=t25_h.tolist())
        checks.append(dict(case=group,independent_energy_error_hartree=max(independent_errors),operator_covariance_error_hartree=covariance,
                           one_factor_counterterm_error_hartree=float(np.max(abs(one['counterterm'])))))
    rows=[]
    for r in selection:
        value=(energies[r['upper']]-energies[r['lower']])*EV
        control=(baseline[r['upper']]-baseline[r['lower']])*EV
        np.testing.assert_allclose(control,r['tPBE0_ev'],rtol=0,atol=1e-10)
        replay=next(x for x in old['rows'] if x['id']==r['id'])
        np.testing.assert_allclose(value,replay['bridge_ev'],rtol=0,atol=1e-10)
        rows.append(dict(id=r['id'],group=r['group'],lower=r['lower'],upper=r['upper'],weight=r['weight'],reference_ev=r['target_ev'],
                         model_ev=value,tPBE0_ev=control,model_error_ev=value-r['target_ev'],tPBE0_error_ev=control-r['target_ev']))
    subsets={'molecules':rows}
    statistics={key:{m:mae(rs,m) for m in ['model_ev','tPBE0_ev']} for key,rs in subsets.items()}
    # Experimental formation enthalpies reconstructed with exactly the same
    # tabulated thermal and zero-point contributions for both hybrid controls.
    hybridpath=args.hybrid/'result.json';hybrid=read(hybridpath)
    names=hybrid['statistics_common_molecules'];assert len(names)==55
    records=hybrid['request']['geometry_and_thermochemistry_records'];hrows=[]
    from ase.formula import Formula
    for r in hybrid['atomization_rows']:
        name=r['molecule'];assert name in names
        record=records[name];counts=Formula(record['symbols']).count()
        constant=record['ZPE']+record['thermal correction']+sum(number*(records[e]['enthalpy']-records[e]['thermal correction']) for e,number in counts.items())
        np.testing.assert_allclose(constant-record['enthalpy'],r['reference_atomization_kcal_mol'],rtol=0,atol=1e-10)
        row=dict(molecule=name,reference_DeltaHf298_kcal_mol=record['enthalpy'])
        for m in ['PBE0','PBE20_C100']:
            value=constant-r[m]['atomization_kcal_mol'];error=value-record['enthalpy']
            np.testing.assert_allclose(error,-r[m]['error_kcal_mol'],rtol=0,atol=1e-10)
            row[m]=dict(DeltaHf298_kcal_mol=value,error_kcal_mol=error)
        hrows.append(row)
    hstats={m:dict(n=55,MAE_kcal_mol=sum(abs(r[m]['error_kcal_mol']) for r in hrows)/55) for m in ['PBE0','PBE20_C100']}
    for m in hstats:np.testing.assert_allclose(hstats[m]['MAE_kcal_mol'],hybrid['statistics'][m]['MAE_kcal_mol'],rtol=0,atol=1e-10)
    for name,value in fingerprints.items():assert sha(Path(name))==value
    output=dict(status='PASS',host=platform.node(),request=dict(driver_sha256=sha(Path(__file__)),operator_owner_sha256=sha(Path(model.__file__)),bridge_owner_sha256=sha(Path(bridge.__file__)),
                occupations_sha256=sha(occpath),selection_source_sha256=sha(selectionpath),hybrid_source_sha256=sha(hybridpath),
                parameter_fitting=False,scale=.67,power=6,root_weight_rule='Equal weights over every physical reference root of each system/CAS',metric='MAE'),
                cases=cases,rows=rows,statistics=statistics,operator_checks=checks,source_fingerprints=fingerprints,
                hybrid_DeltaHf298=dict(rows=hrows,statistics=hstats,basis='3F12-extended',thermal_treatment='Same stored ZPE/thermal terms for both models; no new corrections'),
                scope=dict(molecular='N2 two transitions and H2CO one transition: 3 of EE27; five states, two common operators',
                           basis='jun-cc-pVTZ for both computed MC controls; source uses jul-cc-pVTZ for these molecules',
                           exclusions='Other published molecular entries not computed here; indole and pyridine remain separate application cases.',
                           weighting='Each molecular transition has unit weight; three rows with total weight three.'))
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',MC_MAE=statistics,hybrid_MAE=hstats,cases=len(cases),states=sum(len(v['states']) for v in cases.values())),indent=2),flush=True)


if __name__=='__main__':main()
