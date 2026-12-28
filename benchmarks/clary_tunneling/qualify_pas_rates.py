"""Canonical SCTST model rate constants with explicit bath/action controls.

RRHO reactant and classical rigid-rotor ratio are declared approximations.
Sparse and dense routes retain identical resonant matrices. No physical
remote PES tail is inferred from a local normal form.
"""
import json,time,hashlib
import numpy as np
from qualify_pas_h2co import (
    ARCHIVE,
    C_CM_S,
    HC_OVER_KB_CM_K,
    MASSES,
    OUTPUT,
    REPORT,
    canonical_sctst_flux,
    logrot,
    logvib,
    normal_form,
    pas_coverage_projection,
    serial,
    states,
    transverse_tier_model,
)



def field_fingerprint(H,C,Q,metric,record,previous):
    digest=hashlib.sha256(b'PAS-canonical-order4-window100-RRHO-v1')
    values=[H,C,Q,*metric,np.array(record['reactant_frequencies_cm']),
            np.array(previous['saddle']['xyz_A']),np.array(previous['minimum']['xyz_A']),
            np.array([record['electronic_barrier_cm']])]
    for value in values:digest.update(np.ascontiguousarray(value,dtype=np.float64).tobytes())
    return digest.hexdigest()


def run():
    start=time.perf_counter();record=json.loads(OUTPUT.read_text())
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    archive=dict(np.load(ARCHIVE));reference=dict(np.load(REPORT/'tiered_irc_fields.npz'))
    path_file=REPORT/'pas_irc_transverse_validation.json'
    path=json.loads(path_file.read_text()) if path_file.exists() else None
    temperatures=np.array([500.,600.,800.,1000.,1500.]);beta=HC_OVER_KB_CM_K/temperatures
    xyz=np.array(previous['saddle']['xyz_A']);minimum=np.array(previous['minimum']['xyz_A'])
    logq=np.array([logvib(np.array(record['reactant_frequencies_cm']),T) for T in temperatures])
    logrot_ratio=np.array([logrot(xyz,MASSES,1,T)-logrot(minimum,MASSES,2,T) for T in temperatures])
    out=dict(schema='matrix.pas_model_rates.v1',machine='local laptop',temperatures_K=temperatures,
        energy_zero='reactant electronic minimum; TS electronic barrier included once; reactant vibrational ZPE in Q_R',
        reactant_partition='six-mode RRHO',rotation='classical rigid rotor, sigma_R=2, sigma_TS=1; additional path factor=1',
        basis_control='total stable occupation cutoff; resonances retained within common window 100 cm^-1',
        convergence_tolerances=dict(action=.01,bath=.01,PAS_relative_error=.05),
        physical_global_scattering_claimed=False,charts={})
    target=REPORT/'pas_model_rate_constants.json'
    saved=json.loads(target.read_text()) if target.exists() else {}
    for kind in ['internal','cartesian']:
        H=archive[f'{kind}_H'];metric=tuple(archive[f'{kind}_metric_{key}'] for key in ['G','G1','G2','scalar'])
        C=reference[f'{kind}_0_reference_C'];Q=reference[f'{kind}_0_reference_Q']
        barrier=record['electronic_barrier_cm'];full=normal_form(H,C,Q,metric,barrier=barrier,window=100.)
        fingerprint=field_fingerprint(H,C,Q,metric,record,previous)
        stored=saved.get('charts',{}).get(kind,{})
        rows=stored.get('reference_convergence',[]) if stored.get('field_fingerprint')==fingerprint else []
        item=dict(reference_convergence=rows,models={},field_fingerprint=fingerprint);out['charts'][kind]=item
        for maximum in [6,8,10,12,14]:
            bath=states(maximum)
            for width in ([4.,6.,8.,10.,12.] if maximum==6 else [8.,10.,12.]):
                if any(r['maximum_quanta']==maximum and r['half_width']==width for r in rows):continue
                tic=time.perf_counter()
                try:
                    flux=canonical_sctst_flux(full,bath,action_interval=(-width,width),temperatures_K=temperatures,
                        log_reactant_partition=logq,spectral_backend='sparse_blocks',epsrel=1e-8)
                    row=dict(maximum_quanta=maximum,states=len(bath),half_width=width,
                        rate_s1=np.exp(flux['log_rate']+logrot_ratio),log_flux=flux['log_flux'],
                        quadrature_relative_error=flux['quadrature_relative_error'],
                        largest_resonant_block=max(flux['exact_spectral_block_sizes']),
                        minimum_slope_cm=flux['minimum_certified_slope_cm'],elapsed_s=time.perf_counter()-tic)
                except (ValueError,FloatingPointError,MemoryError) as exc:row=dict(maximum_quanta=maximum,half_width=width,rejected=str(exc))
                rows.append(row);target.write_text(json.dumps(serial(out),indent=2)+'\n')
                print(kind,'reference',maximum,width,row.get('rate_s1',row.get('rejected')),flush=True)
            # Target temperature range is 500--1000 K; 1500 K is a tail diagnostic.
            now=[r for r in rows if 'rate_s1' in r]
            current=next((r for r in now if r['maximum_quanta']==maximum and r['half_width']==12.),None)
            old=next((r for r in now if r['maximum_quanta']==maximum-2 and r['half_width']==12.),None)
            narrow=next((r for r in now if r['maximum_quanta']==maximum and r['half_width']==10.),None)
            if current and old and narrow and maximum>=10:
                bath_change=abs(np.array(current['rate_s1'])/old['rate_s1']-1)
                action_change=abs(np.array(current['rate_s1'])/narrow['rate_s1']-1)
                if max(bath_change[:4])<.01 and max(action_change[:4])<.01:break
        accepted=[r for r in rows if 'rate_s1' in r]
        last=max((r for r in accepted if r['half_width']==12.),key=lambda r:r['maximum_quanta'])
        maximum=last['maximum_quanta'];width=last['half_width'];bath=states(maximum)
        # IRC qualification may run while independent reference convergence is measured.
        if path_file.exists():
            current=json.loads(path_file.read_text())
            if current.get('schema')=='matrix.pas_irc_transverse.v2':path=current
        archive.update(dict(np.load(ARCHIVE)))
        raw=record['charts'][kind]['screening'];refined=record['charts'][kind]['observable_refinement']
        plans={'published_screen':(raw['primary_modes'],raw['auxiliary_modes']),
               'TS_refined':(refined['primary_modes'],refined['auxiliary_modes'])}
        if path and kind in path['charts']:
            plans['IRC_refined']=(path['charts'][kind]['primary_modes'],path['charts'][kind]['auxiliary_modes'])
        fields={}
        for label,(p,a) in plans.items():
            model=pas_coverage_projection(C,Q,reaction_mode=0,primary_modes=p,auxiliary_modes=a)
            fields[label]=(model['cubic'],model['quartic'])
        fields['TS_actual_acquisition']=(archive[f'{kind}_TS_C'],archive[f'{kind}_TS_Q'])
        if f'{kind}_0_path_qualified_C' in archive:
            fields['IRC_actual_acquisition']=(archive[f'{kind}_0_path_qualified_C'],archive[f'{kind}_0_path_qualified_Q'])
        stablep=[i for i in raw['primary_modes'] if i!=0]
        strict=transverse_tier_model(C,Q,reaction_mode=0,primary_modes=stablep,auxiliary_modes=raw['auxiliary_modes'])
        fields['strict_harmonic_spectators']=strict
        for label,(c,q) in fields.items():
            tic=time.perf_counter();trial_metric=metric
            if label=='strict_harmonic_spectators':
                spectators=set(raw['spectator_modes']);G,G1,G2,scalar=metric;jets=[]
                for original in [G1,G2]:
                    jet=original.copy()
                    for index in np.ndindex(jet.shape):
                        if sum(i!=0 for i in index)>=3 and set(index)&spectators:jet[index]=0.
                    jets.append(jet)
                trial_metric=(G,*jets,scalar)
            nf=normal_form(H,c,q,trial_metric,barrier=barrier,window=100.)
            try:
                flux=canonical_sctst_flux(nf,bath,action_interval=(-width,width),temperatures_K=temperatures,
                    log_reactant_partition=logq,spectral_backend='sparse_blocks',epsrel=1e-8)
                rates=np.exp(flux['log_rate']+logrot_ratio)
                item['models'][label]=dict(rate_s1=rates,relative_error=rates/last['rate_s1']-1,
                    elapsed_s=time.perf_counter()-tic,maximum_quanta=maximum,action_half_width=width)
            except (ValueError,FloatingPointError) as exc:item['models'][label]=dict(rejected=str(exc))
            target.write_text(json.dumps(serial(out),indent=2)+'\n');print(kind,label,item['models'][label],flush=True)
        w=np.array(previous['saddle']['signed_frequencies_cm']);tst=[]
        for i,T in enumerate(temperatures):
            lograte=np.log(C_CM_S/beta[i])+logrot_ratio[i]+logvib(w[w>0],T)-logq[i]-beta[i]*barrier
            tst.append(np.exp(lograte))
        item['TST_RRHO_rate_s1']=tst
        # Convergence is assessed per temperature, not inferred from quadrature error.
        prev_n=next(r for r in reversed(accepted) if r['maximum_quanta']==maximum-2 and r['half_width']==width)
        prev_width=next(r for r in reversed(accepted) if r['maximum_quanta']==maximum and r['half_width']==width-2)
        bath_error=abs(np.array(last['rate_s1'])/prev_n['rate_s1']-1)
        action_error=abs(np.array(last['rate_s1'])/prev_width['rate_s1']-1)
        item['numerical_convergence']=dict(bath_last_increment=bath_error,action_last_increment=action_error,
            tested_domain_converged=(bath_error<.01)&(action_error<.01),
            physical_remote_tail_validated=False,infinite_quartic_occupation_extrapolation=False)
        target.write_text(json.dumps(serial(out),indent=2)+'\n')
    out['elapsed_s']=time.perf_counter()-start
    out['qualified_model_temperature_range_K']=[500.,1000.]
    out['qualification_scope']='tested canonical SCTST domain, RRHO reactant; not physical global scattering or completed matched SCT-SCTST'
    target.write_text(json.dumps(serial(out),indent=2)+'\n')
    return out

if __name__=='__main__':run()
