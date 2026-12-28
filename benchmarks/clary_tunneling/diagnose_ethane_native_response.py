"""Paired complete-rate diagnostics; reference replacements never enter the fit."""
import json,pickle,socket
from dataclasses import replace
import numpy as np
import qualify_ethane_native_response as driver
from diagnose_native_residual_anharmonicity import aligned_rows
from compute_reference_lam_rates import source_path,frozen_measure,serial
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from produce_complete_h2co_constants import production_model


def run():
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    folder=driver.ROOT/'docs/reports/native_positive_transverse_response_20261026/H_C2H6'
    out=folder/'component_controls';out.mkdir(exist_ok=True)
    d,*_=driver.original.inputs();nf=pickle.loads((driver.DATA/'TS_full_reference_normal_form.pickle').read_bytes())
    model=production_model(nf,0);states=d['states'];A=model.energies(states)
    minus,plus=[production_model(nf,i).energies(states) for i in (-1,1)]
    weights,wl=frozen_measure(model,states,d['maximum'],folder)
    d.update(nf=nf,model=model,A=A,B=(plus-minus)/2,C=(plus+minus)/2-A,weights=weights,WL=wl)
    p0=d['path'];v0=d['values'];p1,v1,_=source_path(driver.CASE,states,fields_directory=folder/'path_fields')
    lam=d['extra_spectral_sectors'][0]['ground_included_in_source_cm']
    p1=replace(p1,adiabatic_potential_cm=p1.adiabatic_potential_cm+lam);v1=v1+lam
    r0=aligned_rows(folder/'source_adapter/H_C2H6/owner_aligned_fields');r1=aligned_rows(folder/'path_fields')
    arcs=np.array([float(r['arc']) for r in r0])
    if not np.array_equal(arcs,[float(r['arc']) for r in r1]):raise ValueError('same node support required')
    dw=np.array([m['frequencies_cm']-r['frequencies_cm'] for r,m in zip(r0,r1)])
    electronic=np.array([m['electronic_cm']-r['electronic_cm'] for r,m in zip(r0,r1)])[:,None]
    hv=.5*dw.sum(axis=1)[:,None];vac=v1[:,[0]]-v0[:,[0]]-electronic
    he=dw@states.T;excitation=(v1-v1[:,[0]])-(v0-v0[:,[0]])
    parts=dict(electronic=electronic,harmonic_vacuum=hv,anharmonic_vacuum=vac-hv,
        harmonic_excitation=he,anharmonic_excitation=excitation-he)
    if not np.allclose(sum(parts.values()),v1-v0,rtol=0,atol=1e-8):raise ValueError('decomposition failed')
    variants={k:(p0,v0+delta) for k,delta in parts.items()}
    variants['mass_only']=(p1,v0)
    variants['fit_with_reference_harmonic_energies']=(p1,v1-hv-he)
    report=dict(diagnostic_only=True,new_source_observations=0,component_errors_not_additive=True,
        reference='same complete SCTST+SCT on original PES',temperatures_K=d['T'],relative_errors={},
        path_components=[dict(arc=float(s),electronic_cm=float(electronic[i,0]),harmonic_vacuum_cm=float(hv[i,0]),
            anharmonic_vacuum_cm=float((vac-hv)[i,0]),maximum_harmonic_excitation_cm=float(np.max(abs(he[i]))),
            maximum_anharmonic_excitation_cm=float(np.max(abs(excitation[i]-he[i])))) for i,s in enumerate(arcs)])
    reference=np.array(json.loads((folder/'complete_rate_comparison.json').read_text())['rates']['original_PES'])
    for label,(p,v) in variants.items():
        target=out/(label+'.json')
        if target.exists():result=json.loads(target.read_text())
        else:
            d.update(path=p,values=v,output_directory=out/label)
            e,table,_=compute_spectra(d,only_hybrid=True);result=complete_statistics(d,e,table,save_spectra=False)
            target.write_text(json.dumps(serial(result),indent=2)+'\n')
        report['relative_errors'][label]=np.asarray(result['rates'])[0]/reference-1
        (out/'diagnosis.json').write_text(json.dumps(serial(report),indent=2)+'\n')
        print('ETHANE_COMPONENT',label,report['relative_errors'][label],flush=True)


if __name__=='__main__':run()
