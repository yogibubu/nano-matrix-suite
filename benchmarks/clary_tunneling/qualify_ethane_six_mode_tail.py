"""Approved 16-point extension, six conditional SAM profiles; resident owners reused."""
import json
import hashlib
import socket
import argparse
import numpy as np
import qualify_ethane_eight_point_tail as base
ROOT=base.ROOT
SOURCE=base.SOURCE
PREVIOUS=base.OUT
OUT=ROOT/'docs/reports/kinetic_tail_extension_20261102/ethane'
base.OUT=OUT
host_guard=base.host_guard
save=base.save

def acquisition():
    host_guard()
    import numpy as np
    from extend_polyatomic_campaign import chemical_chart, MASSES, ETHANE
    from matrix_smith.local_torsion import build_local_torsion_section
    from matrix_smith.frozen_gic_realization import frozen_gic_realization
    from matrix_smith.evaluation import build_gic_b_matrix
    from matrix_dvr.analytic_surface import validate_sample_plan
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE
    from qualify_public_pes import Surface, EH_KCAL, BOHR_ANG
    p=np.load(SOURCE);xyz=p['xyz'];frequencies=p['frequencies_cm']
    selected=np.argsort(np.where(frequencies>0,frequencies,np.inf))[:6]
    if not np.array_equal(selected,[1,2,3,4,5,6]): raise ValueError('Approved six-mode selection changed')
    plan=json.loads((OUT/'acquisition_plan.json').read_text())
    if plan['status']!='approved' or plan['new_scalar_PES_evaluation_budget']!=16:
        raise ValueError('Explicit sixteen-point extension approval required')
    validate_sample_plan(sample_count=16,sample_budget=16)
    rows=json.loads((ETHANE/'path_chemical.json').read_text())['points']
    center=next(r for r in rows if r['arc_A_sqrt_amu']==0.)
    cov=np.asarray(center['tangent'])*np.repeat(np.sqrt(MASSES),3)
    section=build_local_torsion_section(chemical_chart(),xyz,MASSES,fixed_cartesian_covectors=cov[None])
    kscale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE*BOHR_ANG**2
    full=p['vectors']/np.repeat(np.sqrt(MASSES),3)[:,None]*np.sqrt(kscale/abs(frequencies))[None,:]
    b=np.asarray(build_gic_b_matrix(section.definition,coordinates_angstrom=xyz).rows)
    frame_error=float(np.max(abs(b@full-p['coordinate_displacements'])))
    if frame_error>1e-8: raise ValueError('Native coordinate frame differs from acquired source')
    geom=frozen_gic_realization(section.definition,xyz,MASSES,full[:,selected],OUT/'geometry')
    configurations=[]
    for axis in range(6):
        for v in (-3.,-1.5,1.5,3.):
            q=np.zeros(6);q[axis]=v;x,j,_=geom(q)
            if np.max(abs(section.torsion_displacement(x)))>1e-8:
                raise ValueError('Local torsion not held fixed')
            configurations.append(dict(axis=axis,source_mode=int(selected[axis]),q=q,xyz=x,
                inverse_metric_cm=kscale/np.sum(np.repeat(MASSES,3)*j[:,axis]**2),
                held_out=abs(v)==1.5))
    identity=hashlib.sha256(SOURCE.read_bytes()+(OUT/'acquisition_plan.json').read_bytes()).hexdigest()
    path=OUT/'samples.json'
    ledger=json.loads(path.read_text()) if path.exists() else dict(source_fingerprint=identity,
        original_PES_calls=0,samples=[],host=socket.getfqdn(),frame_error=frame_error,
        origin_cm=float(p['electronic_hartree'])*CM_PER_HARTREE,
        source_modes=selected,source_frequencies_cm=frequencies[selected],
        units='cm^-1 relative to acquired electronic saddle energy')
    if ledger['source_fingerprint']!=identity: raise ValueError('Acquisition checkpoint identity changed')
    if not ledger['samples']:
        original=json.loads((PREVIOUS/'samples.json').read_text())
        for record in original['samples']:
            record=dict(record);record['q']=record['q']+[0.,0.,0.,0.]
            record['reused_from_eight_point_test']=True
            ledger['samples'].append(record)
        ledger['reused_PES_calls']=8
        save(path,ledger)
    completed={tuple(r['q']) for r in ledger['samples']}
    pes=None
    for r in configurations:
        if tuple(r['q']) in completed:continue
        if ledger['original_PES_calls']>=16:raise RuntimeError('Approved PES budget exhausted; no retry or automatic point')
        if pes is None:pes=Surface('C2H6H-rev2019')
        ledger['original_PES_calls']+=1;save(path,ledger)
        energy=float(pes(r['xyz']))/EH_KCAL*CM_PER_HARTREE-ledger['origin_cm']
        if not np.isfinite(energy):raise ValueError('Nonfinite acquired energy')
        r.update(energy_cm=energy);ledger['samples'].append(r);save(path,ledger)
        print('ACQUIRED',r['source_mode'],r['q'].tolist(),energy,'held_out',r['held_out'],flush=True)
    if len(ledger['samples'])!=24:raise RuntimeError('Incomplete finite acquisition')
    print('ACQUISITION COMPLETE',flush=True)


def report():
    host_guard()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records={k:json.loads((OUT/f'rates_{k}_modes.json').read_text()) for k in (2,4,6)}
    old=json.loads((PREVIOUS/'rates.json').read_text())
    replay=float(np.max(abs(np.asarray(records[2]['spectral_rates'])/old['spectral_rates']-1)))
    if replay>1e-12:raise ValueError('Two-mode checkpoint replay failed')
    sample=json.loads((OUT/'samples.json').read_text())
    if sample['original_PES_calls']!=16 or len(sample['samples'])!=24:
        raise ValueError('Approved acquisition accounting differs')
    fit=json.loads((OUT/'fit.json').read_text())
    summary=dict(new_scalar_PES_calls=16,reused_scalar_PES_calls=8,total_profiles=6,
        held_out_used_for_fit=False,maximum_held_out_error_cm=fit['maximum_held_out_error_cm'],
        two_mode_checkpoint_replay_relative_error=replay,
        higher_intermodality='unchanged baseline; no independent mixed-profile validation',
        remaining_untested_profiles=13,
        temperatures_K=records[2]['temperatures_K'],
        rate_change_percent={str(k):(100*np.asarray(r['relative_rate_change'])[0]).tolist() for k,r in records.items()})
    summary['increment_4_to_6_percent_of_4_mode_rate']=(100*(np.asarray(records[6]['spectral_rates'])/records[4]['spectral_rates']-1)[0]).tolist()
    save(OUT/'qualification_summary.json',summary)
    with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42}):
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained')
        axes[0].bar(range(1,7),[r['maximum_held_out_error_cm'] for r in fit['profiles']],color='#287c8e')
        axes[0].set(xlabel='Stable saddle mode',ylabel='Withheld energy error / cm$^{-1}$',title='(a) Independent profile checks')
        for k,c in zip((2,4,6),('#c47e32','#4978ae','#288576')):
            axes[1].plot(records[k]['temperatures_K'],summary['rate_change_percent'][str(k)],'-o',ms=3,color=c,label=f'{k} modes')
        axes[1].axhline(0,lw=.6,color='#999999');axes[1].legend(frameon=False)
        axes[1].set(xlabel='Temperature / K',ylabel='Complete rate change / %',title='(b) Accumulation in molecular rates')
        fig.savefig(OUT/'ethane_six_mode_control.pdf');fig.savefig(OUT/'ethane_six_mode_control.png',dpi=200);plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['acquire','spectra','support','rates','report'])
    args=parser.parse_args()
    if args.stage=='acquire': acquisition()
    elif args.stage=='spectra':
        # Reuse completed eigensolutions for the unchanged first two profiles.
        import shutil
        for path in PREVIOUS.glob('spectrum_mode*.npz'):
            shutil.copy2(path,OUT/path.name)
        base.spectra()
    elif args.stage=='support': base.support()
    elif args.stage=='report': report()
    else:
        for count in (2,4,6):
            base.rates(replacement_count=count,output_name=f'rates_{count}_modes.json')
