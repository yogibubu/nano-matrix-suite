"""Unfitted paired electronic origins with the acquired molecular rate model.

Reuse the resident SCTST/SCT transmission, spectral convolution and Ar master
equation drivers. No electronic evaluations or angular samples are acquired.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,os,shutil
from calibrate_methanol_reference import checked_host,link_children,execute,DRIVERS

HARTREE_TO_KJ=2625.4996394799


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def barriers(source,out):
    """Recompute every barrier increment independently from saved energies."""
    raw={name:json.loads((source/(name+'.json')).read_text()) for name in
        ['lambda_junTZ','ccsdtq_DZ','cbs_scalar','cv','dboc']}
    if raw['lambda_junTZ']['comparison_completed'] is not True:raise ValueError('complete paired Lambda data required')
    for name in ['cbs_scalar','cv','dboc']:
        if raw[name]['stage']!='completed':raise ValueError('incomplete correction: '+name)
    def diff(values):return (values['TS']-values['OH']-values['methanol'])*HARTREE_TO_KJ
    dz=raw['ccsdtq_DZ']['results']
    increments={}
    for method in ['CCSDT(Q)','CCSD(T)_L']:
        increments[method]=diff({c:dz[c]['RHF' if c=='methanol' else 'UHF'][method] for c in ['TS','OH','methanol']})
    beyond=increments['CCSDT(Q)']-increments['CCSD(T)_L']
    cbs=raw['cbs_scalar']['values']
    cbs_increment=diff({c:cbs[c]['CCSD_F12b_QZ']-cbs[c]['CCSD_junTZ'] for c in cbs})
    scalar=diff({c:cbs[c]['DKH2']-cbs[c]['NR'] for c in cbs})
    cv=diff({c:v['AE']-v['FC'] for c,v in raw['cv']['energies_hartree'].items()})
    dboc=diff({c:v['DBOC'] for c,v in raw['dboc']['values'].items()})
    rows=[]
    lambda_rows=raw['lambda_junTZ']['MRCC_rows']
    for ref in ['UHF','ROHF']:
        values={}
        for case,key in [('OH','OH'),('methanol','methanol'),('R1_TS_1','TS')]:
            row=next(r for r in lambda_rows if r['case']==case and r['reference']==('RHF' if case=='methanol' else ref))
            values[key]=row['energies_hartree']['CCSD(T)_L']
        origin=diff(values);spin_free=origin+beyond+cbs_increment+cv+scalar+dboc
        row=dict(reference=ref,CCSD_T_Lambda_junTZ_kj_mol=origin,
            UHF_CCSDTQ_minus_CCSD_T_Lambda_DZ_kj_mol=beyond,CBS_CCSD_kj_mol=cbs_increment,
            CV_kj_mol=cv,scalar_relativistic_kj_mol=scalar,DBOC_kj_mol=dboc,
            spin_free_barrier_kj_mol=spin_free,OH_spin_orbit_barrier_increment_kj_mol=.460,
            barrier_with_OH_SO_without_ZPE_kj_mol=spin_free+.460,empirical_shift_kj_mol=0.)
        rows.append(row)
        value=dict(schema='matrix.kinetics.fixed_barrier_reference.v1',scenario='composite_'+ref,
            spin_free_adjusted_barriers_kj_mol={'CH':spin_free,'OH':15.501},
            OH_ground_SO_shift_kj_mol=-.460,empirical_increase_kj_mol=0.,published_ZPE_used=False,
            CH_components=row,OH_source='Nguyen, Ruscic, Stanton 2019 Table I, without the 1.55 kJ/mol empirical increase',
            doi='10.1063/1.5081827',source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob('*.json'))},
            common_increment_policy='UHF DZ post-Lambda increment and the same CBS/CV/scalar/DBOC increments applied to both orbital references')
        save(out/(ref+'_reference.json'),value)
    result=dict(rows=rows,conventional_comparisons=raw['lambda_junTZ']['barrier_decomposition'],
        ROHF_minus_UHF_final_kj_mol=rows[1]['spin_free_barrier_kj_mol']-rows[0]['spin_free_barrier_kj_mol'],
        source_evaluations=0,empirical_shift_kj_mol=0.)
    save(out/'barriers.json',result);return result


def prepare(root,label,reference):
    trial=root/'composite_barriers_20261104'/label;trial.mkdir(parents=True,exist_ok=True)
    if not (trial/'packages').exists():(trial/'packages').symlink_to(root/'packages',target_is_directory=True)
    molecular=trial/'molecular';original=root/'molecular'
    link_children(original,molecular,exclude=('complete_rates_input','output'))
    job=molecular/'complete_rates_input';old=original/'complete_rates_input'
    link_children(old,job,exclude=('output',))
    link_children(old/'output',job/'output',exclude=('rate_assembly',))
    rate=job/'output/rate_assembly';oldrate=old/'output/rate_assembly'
    link_children(oldrate,rate,exclude=('R2',));link_children(oldrate/'R2',rate/'R2',exclude=('IRC_transverse',))
    link_children(oldrate/'R2/IRC_transverse',rate/'R2/IRC_transverse',exclude=('Stanton_adjusted',))
    link_children(original/'output',molecular/'output',exclude=('master_equation',))
    link_children(original/'output/master_equation',molecular/'output/master_equation',exclude=('CH_stanton_adjusted','Stanton_adjusted_pressure'))
    drivers=trial/'benchmarks/master_equation';drivers.mkdir(parents=True,exist_ok=True)
    for name in (*DRIVERS,'molecular_barrier_controls.py'):
        src=root/'benchmarks/master_equation'/name;dst=drivers/name
        if dst.exists() and dst.read_bytes()!=src.read_bytes():raise ValueError('preserved driver changed: '+name)
        if not dst.exists():shutil.copy2(src,dst)
    dst=trial/'barrier_reference.json'
    if dst.exists() and dst.read_bytes()!=reference.read_bytes():raise ValueError('preserved electronic origin changed')
    if not dst.exists():shutil.copy2(reference,dst)
    return trial


def run(root,source,out):
    checked_host();out.mkdir(parents=True,exist_ok=True);barriers(source,out)
    for label in ['UHF','ROHF']:
        trial=prepare(root,label,out/(label+'_reference.json'))
        os.environ['MATRIX_BARRIER_REFERENCE_JSON']=str(trial/'barrier_reference.json')
        oh=trial/'molecular/complete_rates_input/output/rate_assembly/R2/IRC_transverse/Stanton_adjusted'
        if label=='ROHF' and not oh.exists():
            shared=root/'composite_barriers_20261104/UHF/molecular/complete_rates_input/output/rate_assembly/R2/IRC_transverse/Stanton_adjusted'
            if not (shared/'rates_dx8_de2.5.json').exists():raise ValueError('completed common O-H flux required')
            oh.symlink_to(shared,target_is_directory=True)
        if not (oh/'rates_dx8_de2.5.json').exists():execute(trial,'prepare_stanton_adjusted_OH.py',['--prepare-oh'])
        execute(trial,'complete_CH_microcanonical.py',['--stanton-adjusted','--shard','0'])
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(execute,trial,'complete_CH_microcanonical.py',['--stanton-adjusted','--shard',str(i)]) for i in range(1,4)]
            for future in futures:future.result()
        execute(trial,'collect_complete_CH_microcanonical.py',['--stanton-adjusted'])
        for step in ['6.25','12.5']:
            execute(trial,'complete_pressure_rates.py',['--stanton-adjusted','--step',step])
        rate=trial/'molecular/output/master_equation/Stanton_adjusted_pressure'
        fine=json.loads((rate/'de6.25_E20000_a200.json').read_text());coarse=json.loads((rate/'de12.5_E20000_a200.json').read_text())
        changes=[]
        for f,c in zip(fine['rows'],coarse['rows']):
            if (f['temperature_K'],f['pressure_Pa'])!=(c['temperature_K'],c['pressure_Pa']):raise ValueError('comparison conditions differ')
            changes.extend(abs(c['rates_cm3_molecule_s'][p]/f['rates_cm3_molecule_s'][p]-1) for p in ['H2O+CH2OH','H2O+CH3O'])
        if max(changes)>.005:raise ValueError('regraining exceeds the established 0.5% gate')
        save(out/(label+'_rates.json'),fine)
        save(out/(label+'_qualification.json'),dict(maximum_regraining_relative_difference=float(max(changes)),
            maximum_flux_closure=max(r['flux_closure'] for r in fine['rows']),
            maximum_stationary_residual=max(r['stationary_relative_residual'] for r in fine['rows']),
            barrier_reference=json.loads((trial/'barrier_reference.json').read_text()),new_electronic_points=0))
        print('COMPOSITE RATES COMPLETE',label,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--sources',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root.resolve(),a.sources.resolve(),a.output.resolve())
