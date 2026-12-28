"""Hessian VTST factorization on existing OH+CH4 fields, as requested.

Uses the shared canonical variational owner. Native anharmonic, WL, DVR and
rotational statistics of the original rates remain intact. The variational
factor alone uses harmonic transverse Hessians and geometry rotor ratios.
"""
import csv, hashlib, json
from pathlib import Path
import numpy as np
from compute_reference_lam_rates import ROOT, DEST, SPECS, T, serial
from matrix_kinetics.variational_path import canonical_variational_path_flux
from matrix_kinetics.rates import HC_OVER_KB_CM_K


def run():
    out=ROOT/'docs/reports/oh_ch4_improvement_audit_20261025/vtst';out.mkdir(exist_ok=True)
    source=DEST/'OH_CH4/rates.json';source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    rates=json.loads(source.read_text());beta=HC_OVER_KB_CM_K/T
    if not np.array_equal(rates['temperatures_K'],T):raise ValueError('temperature mismatch')
    fields=DEST/'OH_CH4/owner_aligned_fields';manifest=json.loads((fields/'fields.json').read_text())
    paths=sorted([ROOT/r['file']for r in manifest['nodes']],key=lambda p:float(np.load(p)['arc']))
    logs=[];rotation=[];arcs=[];electronic=[];masses=np.array(SPECS['OH_CH4']['masses'])
    for path in paths:
        d=dict(np.load(path));w=d['frequencies_cm']
        if np.any(w<=0):raise ValueError('nonpositive transverse SAM Hessian; no clipping')
        logs.append(-beta*.5*w.sum()-np.log(-np.expm1(-beta[:,None]*w)).sum(axis=1))
        x=d['xyz']-np.average(d['xyz'],axis=0,weights=masses)
        inertia=np.eye(3)*np.einsum('i,ij,ij->',masses,x,x)-np.einsum('i,ij,ik->jk',masses,x,x)
        sign,logdet=np.linalg.slogdet(inertia)
        if sign<=0:raise ValueError('nonpositive rotor inertia')
        rotation.append(.5*logdet);arcs.append(float(d['arc']));electronic.append(float(d['electronic_cm']))
    center=arcs.index(0.);rotation=np.array(rotation)
    external=np.repeat((rotation-rotation[center])[:,None],len(T),axis=1);controls={}
    for name,ext in [('Hessians_only',np.zeros_like(external)),('Hessians_and_geometry_rotation',external)]:
        cvt=canonical_variational_path_flux(arcs,electronic,logs,temperatures_K=T,log_reactant_partition=np.zeros(len(T)),log_external_partition_ratio=ext)
        delta=cvt['log_surface_rates']-cvt['log_surface_rates'][center]
        gamma=np.exp(cvt['log_rates']-cvt['log_surface_rates'][center])
        controls[name]=dict(factor=gamma,arc_A_sqrt_amu=cvt['dividing_surface_arc'],free_energy_increase_cm=-np.log(gamma)/beta,log_relative_flux_by_node=delta,delta_G_by_node_cm=-delta/beta[None,:])
    chosen=controls['Hessians_and_geometry_rotation'];gamma=chosen['factor']
    if np.any(gamma<=0)or np.any(gamma>1+1e-12):raise ValueError('invalid variational flux ratio')
    names=rates['names'];original=np.array(rates['rates']);corrected=original.copy();applied=['SCTST','Wagner','SCTST+SCT']
    for name in applied:corrected[names.index(name)]*=gamma
    references=[r for r in json.loads((ROOT/'docs/reports/kinetics_independent_references_20261025/references.json').read_text())['sources']if r.get('case')=='OH_CH4']
    comparison=[]
    for ref in references:
        for temperature,value in zip(ref['temperatures_K'],ref['rates']):
            ids=np.flatnonzero(T==temperature)
            if not len(ids):continue
            j=int(ids[0])
            for name in applied:
                i=names.index(name);comparison.append(dict(reference_id=ref['id'],T_K=temperature,method=name,original_rate=original[i,j],corrected_rate=corrected[i,j],reference_rate=value,corrected_over_reference=corrected[i,j]/value))
    result=dict(schema='matrix.oh_ch4.hessian_vtst_factorization.v1',temperatures_K=T,names=names,original_rates=original,corrected_rates=corrected,units=rates['units'],factor_applied_to=applied,controls=controls,selected_control='Hessians_and_geometry_rotation',arc_grid_A_sqrt_amu=arcs,independent_comparisons=comparison,
        equation='Gamma(T)=min_s k_GTST(s,T)/k_GTST(0,T); k_VTST_model=Gamma*k_original_model',
        ratio_model='harmonic SAM ZPE and exact harmonic thermal partition from transverse Hessians; geometry-only classical rotor inertia ratio',
        production_statistics_preserved='native VPT2 vacuum, HDCPT2 excited states and regularization, Wang-Landau measure, SAM-LAM-rotation convolution',
        LAM='existing TS torsion DVR frozen in the ratio and therefore cancels; no new observations',
        pure_SCT='original path-based SCT retained without an additional factor',factorization_approximation=True,dynamically_exact_recrossing=False,hybrid_double_counting_excluded=False,
        finite_existing_path_grid=True,continuous_dividing_surface_qualified=False,absolute_accuracy_qualified=False,original_rates_overwritten=False,new_PES_points=0,new_electronic_jobs=0,
        source_rates_file=str(source.relative_to(ROOT)),source_rates_sha256=source_hash,source_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_fields_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in paths})
    (out/'qualification.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    with(out/'rates.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['T_K','s_var_A_sqrt_amu','Gamma_VTST','DeltaG_cm',*[n+'_original'for n in names],*[n+'_VTST'for n in applied]])
        for j,t in enumerate(T):w.writerow([t,chosen['arc_A_sqrt_amu'][j],gamma[j],chosen['free_energy_increase_cm'][j],*original[:,j],*[corrected[names.index(n),j]for n in applied]])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=source_hash:raise ValueError('original rates changed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
    for j,t in enumerate(T):
        if t in [200,300,500,1000]:ax[0].plot(arcs,chosen['delta_G_by_node_cm'][:,j],'.-',label=f'{t:g} K')
    ax[0].set(xlim=(-.5,.15),xlabel='s / Å √amu',ylabel='ΔG(s,T) − ΔG(0,T) / cm⁻¹',title='Collo variazionale dai Hessiani');ax[0].axvline(-.15,color='.5',ls=':',lw=1);ax[0].legend(fontsize=8)
    for name in applied:ax[1].semilogy(1000/T,corrected[names.index(name)],'.-',label=name+' × Γ')
    ax[1].semilogy(1000/T,original[names.index('SCTST+SCT')],'--',color='.6',label='Raccordo originale')
    for ref in references:ax[1].semilogy(1000/np.array(ref['temperatures_K']),ref['rates'],'s',mfc='none',label='RPMD '+str(ref['year']))
    ax[1].set(xlabel='1000/T / K⁻¹',ylabel='k / cm³ molecule⁻¹ s⁻¹',title='Fattorizzazione VTST e tunnelling');ax[1].legend(fontsize=7)
    fig.savefig(out/'vtst_rates.png',dpi=190);fig.savefig(out/'vtst_rates.pdf');plt.close(fig)
    for j,t in enumerate(T):print(t,gamma[j],chosen['arc_A_sqrt_amu'][j],corrected[names.index('SCTST'),j],corrected[names.index('SCTST+SCT'),j])
    return result


if __name__=='__main__':run()
