"""Publish frozen reaction-constrained results with unchanged statistical controls.

Run on the verified compute host. No potential or electronic observations are
acquired. The optional 393 K calculation reuses the completed energy-resolved
network and reports a branching fraction only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def run(root, metadata, output):
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matrix_kinetics.master_equation.xyzin import load_request
    from matrix_kinetics.master_equation.workflow import run_request

    output.mkdir(parents=True, exist_ok=True)
    def load(path):
        return json.loads(Path(path).read_text())
    source = root/'results'
    summary = dict(compute_host=host, new_source_evaluations=0,
                   geometry_allocation='constant-mass total branch lengths',
                   energy_definition='product minus reactant, ground channel for all occupations')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'pdf.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
    colors = ['#647788', '#a45032', '#216b87', '#795d99']
    def save(fig, name):
        fig.savefig(output/(name+'.pdf'))
        fig.savefig(output/(name+'.png'), dpi=180)
        plt.close(fig)
    def table(name, header, rows):
        text = [r'\begin{tabular}{'+'r'*len(header)+'}', r'\toprule',
                ' & '.join(header)+r'\\', r'\midrule']
        text += [' & '.join(row)+r'\\' for row in rows]
        text += [r'\bottomrule', r'\end{tabular}']
        (output/(name+'.tex')).write_text('\n'.join(text)+'\n')
    def sci(v):
        power = int(np.floor(np.log10(v)))
        return f'${v/10.**power:.3f}\\times10^{{{power}}}$'

    methane = load(source/'HCH4_allT/constrained_rates_s8_e384.json')
    mt = np.array(methane['temperatures_K'])
    mr = np.array(methane['statistics']['rates'])
    local = np.array([5.257506801771577e-28,4.447018462380362e-24,1.2877144558543777e-21,6.434813117572154e-20])
    wagner = np.array([7.819795699027545e-26,1.9575822910556704e-23,2.1969662270771335e-21,8.245508799358837e-20])
    np.array([3.439434558230493e-25,8.155708320440639e-23,5.643587656167603e-21,1.5228417787274512e-19])
    refs = np.array([4.6e-25,5.7e-23,3.1e-21,8.4e-20])
    summary['methane'] = dict(temperatures_K=mt.tolist(), rates=mr.tolist(),
        constrained_over_local=(mr[2,:4]/local).tolist(),
        reference_deviation_percent=(100*(mr[2,:4]/refs-1)).tolist())
    # The potential panel uses the same ground field and global allocation as production.
    from matrix_kinetics.advanced_tunneling import SCTPath
    from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore, PathLengthShearedCore
    from matrix_kinetics.switched_continuation import SwitchedPathContinuation
    p = np.load(metadata/'methane_prepared.npz')
    j = np.flatnonzero(p['keep'])[0]
    path = SCTPath(p['arc'],p['values'][:,0],p['mass'],p['turn'],p['curvature'],
                   'native_regularized_HDC_path','HCH4:SMITH:C3v','curvilinear_surface',True)
    abc = [float(p[k][j]) for k in ['A_cm','B_cm','C_cm']]
    lengths = methane['path_lengths_constant_mass_bohr_sqrt_u']
    core = PathLengthShearedCore(ReactionAsymmetricCore(*abc,reaction_energy_cm=methane['reaction_energy_cm']),
                                left_length=lengths[0],right_length=lengths[1])
    model = SwitchedPathContinuation(path,core)
    x = np.linspace(-1.2,1.,1001)
    fig,ax = plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for v,label,c,style in [(model.source(x),'SCT path',colors[2],'-'),
                           (model.potential(x),'Constrained continuation',colors[1],'-')]:
        ax[0].plot(x,v,label=label,color=c,ls=style)
    ax[0].set(xlabel=r'Action coordinate / bohr $\sqrt{u}$',ylabel=r'Energy / cm$^{-1}$',
              ylim=(10700,14600),title='(a) Ground-channel potential')
    ax[0].legend(frameon=False,fontsize=8,loc='lower center')
    for v,label,c in [(local,'Local SCTST',colors[3]),(wagner,'SCTST + Wagner',colors[2]),
                      (mr[2,:4],'Constrained SCTST + SCT',colors[1])]:
        ax[1].semilogy(mt[:4],v,'o-',label=label,color=c,ms=3.5)
    ax[1].semilogy(mt[:2],refs[:2],'ks',mfc='white',label='Same-PES instanton')
    ax[1].semilogy(mt[2:4],refs[2:],'k*',label='Same-PES quantum dynamics')
    ax[1].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',
              title='(b) Matched statistical populations')
    ax[1].legend(frameon=False,fontsize=7.6,loc='lower right')
    save(fig,'reaction_core_comparison')

    # Variational factors remain statistical flux ratios, independent of the core replacement.
    ammonia = load(source/'H_NH3_lengths_refined/rates.json')
    factors = load(metadata/'nh3_anharmonic_rates.json')['rows']
    nt = ammonia['temperatures_K']; nr = ammonia['rates'][2]
    nrows = []
    for t,k,f in zip(nt,nr,factors):
        if t != f['T_K']:
            raise ValueError('ammonia factor temperatures do not match')
        row = dict(T_K=t,raw_rate=k)
        for name in ['harmonic','five_Hessian','complete_field']:
            row[name+'_factor']=f[name+'_factor'];row[name+'_rate']=k*f[name+'_factor']
        if 'reference_rate' in f:
            row['reference_rate']=f['reference_rate']
            for name in ['raw','harmonic','five_Hessian','complete_field']:
                row[name+'_deviation_percent']=100*(row[name+'_rate']/row['reference_rate']-1)
        nrows.append(row)
    summary['ammonia']=nrows
    powers={300:-20,500:-16,600:-15,1000:-13}; nw={300:5.267,500:1.745,600:1.498,1000:1.435}
    rows=[]
    for row in nrows:
        t=int(row['T_K'])
        if t in powers:
            power=powers[t]
            rows.append([str(t),f'$10^{{{power}}}$',f'{nw[t]:.3f}']+
                        [f'{row[k]/10.**power:.3f}' for k in ['raw_rate','harmonic_rate','five_Hessian_rate','reference_rate']])
    table('nh3_main_table',['$T$/K','Scale','+Wagner','Hybrid',r'$\Gamma_h k$',r'$\Gamma_{\rm MT} k$','Reference'],rows)
    fig,ax=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for key,label,c in [('raw','Saddle-based',colors[0]),('harmonic','Harmonic variational',colors[2]),
                         ('five_Hessian','Anharmonic, five Hessians',colors[1])]:
        ax[0].semilogy(nt,[r[key+'_rate'] for r in nrows],'o-',ms=3,label=label,color=c)
    refrows=[r for r in nrows if 'reference_rate' in r]
    ax[0].semilogy([r['T_K'] for r in refrows],[r['reference_rate'] for r in refrows],'ks',mfc='white',label='Published variational reference')
    ax[0].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(a) Ammonia abstraction')
    ax[0].legend(frameon=False,fontsize=7.2)
    for key,label,c in [('harmonic','Harmonic',colors[2]),('five_Hessian','Anharmonic, five Hessians',colors[1]),('complete_field','Anharmonic, complete fields',colors[0])]:
        ax[1].plot(nt,[r[key+'_factor'] for r in nrows],'o-',ms=3,label=label,color=c)
    ax[1].set(xlabel='Temperature / K',ylabel='Variational factor',ylim=(0,1),title='(b) Statistical bottleneck')
    ax[1].legend(frameon=False,fontsize=7.4,loc='lower right');save(fig,'nh3_anharmonic_rates')

    ethane=load(source/'ethane_coupled_vectorized/rates.json')
    er=load(metadata/'ethane_references.json'); et=np.array(ethane['temperatures_K']);ek=np.array(ethane['rates'])
    idx=[i for i,t in enumerate(et) if t in er['temperatures_K']]
    ei=[er['temperatures_K'].index(et[i]) for i in idx]; eref=np.array(er['RPMD'])[ei]
    edev=100*(ek[:,idx]/eref-1)
    summary['ethane']=dict(temperatures_K=et[idx].tolist(),reference_rates=eref.tolist(),
        deviation_percent=edev.tolist(),mean_absolute_deviation_percent=np.mean(abs(edev),axis=1).tolist(),
        maximum_absolute_deviation_percent=np.max(abs(edev),axis=1).tolist(),
        maximum_sampling_relative_standard_error=float(np.max(ethane['sampling_relative_standard_error'])),
        maximum_omitted_SAM_relative_upper=float(np.max(ethane['omitted_SAM_relative_upper'])),
        maximum_omitted_LAM_relative_upper=float(np.max(ethane['omitted_LAM_relative_upper'])))
    eg=load(metadata/'ethane_harmonic_factors.json')
    summary['ethane']['harmonic_sensitivity_rates']=[float(k*g) for k,g in zip(ek[2],eg['Gamma_harmonic'])]
    fig,ax=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for i,label,c in [(0,'SCT',colors[2]),(2,'Constrained SCTST + SCT',colors[1])]:
        ax[0].semilogy(et,ek[i],'o-',label=label,color=c,ms=3)
        ax[1].plot(et[idx],ek[i,idx]/eref,'o-',label=label,color=c,ms=3)
    ax[0].semilogy(et[idx],eref,'ks',mfc='white',label='Same-PES RPMD')
    ax[0].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(a) Ethane abstraction')
    ax[1].axhline(1,color='0.5',lw=.8);ax[1].set(xlabel='Temperature / K',ylabel='Rate / RPMD rate',title='(b) Same-surface comparison')
    for a in ax:a.legend(frameon=False,fontsize=8)
    save(fig,'complete_ethane_accuracy')

    # Same completed energy-resolved network; only injection normalization cancels.
    meth={};branch={}
    for ref in ['UHF','ROHF']:
        full=load(source/'methanol_pressure'/f'{ref}_de6.25.json')
        meth[ref]=[r for r in full['rows'] if r['pressure_Pa']==1e5]
        request=load_request(source/'methanol_pressure'/f'{ref}_de6.25.xyzin')
        request['temperatures_K']=[298.,393.];request['pressures_Pa']=[1e5]
        request['capture']['reactant_log_partition_per_cm3']=[0.,0.]
        request['execution'].update(workers=2,cpu_budget=2,threads_per_worker=1,
            checkpoint_directory=str(output/(ref+'_branch_checkpoints')))
        b=run_request(request);branch[ref]=[]
        for row in b['rows']:
            v=row['rates_cm3_molecule_s'];branch[ref].append(dict(T_K=row['temperature_K'],
                CH3O_fraction=v['H2O+CH3O']/(v['H2O+CH3O']+v['H2O+CH2OH'])))
        row=next(r for r in meth[ref] if r['temperature_K']==298)
        v=row['rates_cm3_molecule_s'];expected=v['H2O+CH3O']/(v['H2O+CH3O']+v['H2O+CH2OH'])
        if abs(expected-branch[ref][0]['CH3O_fraction'])>1e-9:
            raise ValueError('branch normalization replay differs')
    mrows=[]
    for u,r in zip(meth['UHF'],meth['ROHF']):
        t=u['temperature_K'];v=u['rates_cm3_molecule_s'];w=r['rates_cm3_molecule_s']
        total=v['H2O+CH2OH']+v['H2O+CH3O'];rt=w['H2O+CH2OH']+w['H2O+CH3O']
        row=dict(T_K=t,UHF_CH=v['H2O+CH2OH'],OH=v['H2O+CH3O'],UHF_total=total,ROHF_total=rt,
                 CH3O_fraction=v['H2O+CH3O']/total)
        for name,value,low,high in [('Dillon',6.67e-18*t*t*np.exp(140/t),210,351),
                                   ('Zaczek',5.71e4/6.02214076e23*t**2.62*np.exp(343/t),210,1231)]:
            if low<=t<=high:row[name]=value;row[name+'_deviation_percent']=100*(total/value-1)
        mrows.append(row)
    rows=[[f"{r['T_K']:.0f}"]+[f'{r[k]*1e12:.4f}' for k in ['UHF_CH','OH','UHF_total','ROHF_total']] for r in mrows]
    table('methanol_rates_table',['$T$/K','C--H (UHF)','O--H','Total (UHF)','Total (ROHF)'],rows)
    pressure=[];regrain=[];residual=[];closure=[]
    for ref in ['UHF','ROHF']:
        fine=load(source/'methanol_pressure'/f'{ref}_de6.25.json')['rows']
        coarse=load(source/'methanol_pressure'/f'{ref}_de12.5.json')['rows']
        for row,cr in zip(fine,coarse):
            if (row['temperature_K'],row['pressure_Pa'])!=(cr['temperature_K'],cr['pressure_Pa']):raise ValueError('grain rows differ')
            regrain.extend(abs(row['rates_cm3_molecule_s'][k]/cr['rates_cm3_molecule_s'][k]-1) for k in ['H2O+CH2OH','H2O+CH3O'])
            residual.append(row['stationary_relative_residual']);closure.append(row['flux_closure'])
        for t in sorted({r['temperature_K'] for r in fine}):
            values=[sum(r['rates_cm3_molecule_s'][k] for k in ['H2O+CH2OH','H2O+CH3O']) for r in fine if r['temperature_K']==t and r['pressure_Pa']>0]
            pressure.append((max(values)-min(values))/min(values))
    summary['methanol']=dict(rows=mrows,branching=branch,maximum_pressure_relative_span=max(pressure),
        maximum_regraining_relative_difference=max(regrain),maximum_flux_closure=max(closure),maximum_stationary_residual=max(residual),
        maximum_ROHF_UHF_total_relative_difference=max(abs(r['ROHF_total']/r['UHF_total']-1) for r in mrows))
    fig,ax=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    t=np.array([r['T_K'] for r in mrows]);ch=np.array([r['UHF_CH'] for r in mrows])*1e12;oh=np.array([r['OH'] for r in mrows])*1e12
    for v,label,c,style in [(ch+oh,'Total, UHF composite',colors[0],'-'),
        (np.array([r['ROHF_total'] for r in mrows])*1e12,'Total, ROHF composite','0.5','--'),
        (ch,'C–H abstraction',colors[2],'-'),(oh,'O–H abstraction',colors[1],'-')]:
        ax[0].semilogy(t,v,style,marker='o' if style=='-' else None,ms=3,color=c,label=label)
    dt=np.linspace(210,351,100);ax[0].plot(dt,6.67e-18*dt**2*np.exp(140/dt)*1e12,':',color='#557443',label='Dillon correlation')
    ax[0].errorbar([298],[.95],yerr=[.05],fmt='kD',mfc='white',ms=4,label='298 K measurement')
    ax[0].set(xlabel='Temperature / K',ylabel=r'$k$ / ($10^{-12}$ cm$^3$ molecule$^{-1}$ s$^{-1}$)',title='(a) No empirical shifts')
    ax[0].legend(frameon=False,fontsize=7.2)
    ax[1].plot(t,100*ch/(ch+oh),'o-',color=colors[2],ms=3,label=r'CH$_2$OH + H$_2$O')
    ax[1].plot(t,100*oh/(ch+oh),'s-',color=colors[1],ms=3,label=r'CH$_3$O + H$_2$O')
    ax[1].errorbar([298,393],[11,22],yerr=[3,7],fmt='kD',mfc='white',ms=4,capsize=2,label=r'Measured CH$_3$O fraction')
    ax[1].set(xlabel='Temperature / K',ylabel='Product fraction / %',ylim=(0,100),title='(b) Product branching')
    ax[1].legend(frameon=False,fontsize=7.4,loc='center right');save(fig,'methanol_composite_rates')

    # Full-precision archival tables for the common model, separate from symmetric ablations.
    rows=[]
    for case,rel in [(r'\ce{H2CO}','H2CO_lengths_refined/rates.json'),(r'\ce{H + NH3}','H_NH3_lengths_refined/rates.json'),(r'\ce{OH + CH4}','OH_CH4_lengths_refined/rates.json')]:
        data=load(source/rel)
        for t,a,b in zip(data['temperatures_K'],data['rates'][0],data['rates'][2]):
            rows.append([case,f'{t:.0f}',sci(a),sci(b),f'{100*(b/a-1):+.2f}'])
    table('other_core_rates',['System','$T$/K','Symmetric','Constrained',r'Change/\%'],rows)
    for name,t,rates in [('methane',mt,mr),('ethane',et,ek)]:
        table(name+'_all_rates',['$T$/K', 'Symmetric', 'Constrained'],
              [[f'{tt:.0f}',sci(a),sci(b)] for tt,a,b in zip(t,rates[0 if name=='methane' else 1],rates[2])])
    summary['source_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source.rglob('rates.json')) if p.parent.name in ['H2CO_lengths_refined','H_NH3_lengths_refined','OH_CH4_lengths_refined','ethane_coupled_vectorized']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root.resolve(),a.metadata.resolve(),a.output.resolve())
