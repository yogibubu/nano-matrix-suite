"""Reuse acquired pair energies with a jet-preserving rational interaction.

Parity-resolved rational amplitudes retain all local mixed derivatives.
The pole-free exterior cap uses training data only. No PES callback or
acquisition stage is available.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p)for p in sorted((ROOT/'packages').glob('*/src'))]
OLD=ROOT/'docs/reports/ethane_mixed_tail_20261102'
DIAGONAL=ROOT/'docs/reports/kinetic_tail_extension_20261102/ethane'
OUT=ROOT/'docs/reports/ethane_strong_pair_refit_20261102'


def guard():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise RuntimeError('Verified Mac Studio required')


def save(path,data):
    def default(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(data,default=default,indent=2,allow_nan=False)+'\n')


def diagonal_profiles():
    from matrix_dvr.hermite_field import HermiteResidualField
    from matrix_dvr.regularized_modes import regularized_transverse_potential,completed_diagonal_metric
    data=json.loads((DIAGONAL/'fit.json').read_text());profiles={}
    for row in data['profiles']:
        residual=HermiteResidualField.from_dict(row['residual'])
        def potential(q,row=row,residual=residual):
            q=np.asarray(q)
            parent=regularized_transverse_potential(q,row['frequency_cm'],row['cubic_cm'],row['quartic_cm'],model=row['parent'],damping_radius=row['radius'],wall_height_cm=0.)[0]
            return parent+residual.evaluate(q.reshape(-1,1))[:,0].reshape(q.shape)
        def metric(q,row=row):
            return completed_diagonal_metric(q,row['metric_zero_cm'],row['metric_first_cm'],row['metric_second_cm'],damping_radius=row['radius'])[0]
        profiles[row['source_mode']]=(potential,metric)
    return profiles


def fit():
    guard();OUT.mkdir(exist_ok=True)
    from matrix_dvr.rational_pair import fit_rational_pair_interaction
    diagonal=diagonal_profiles()
    source=json.loads((OLD/'fit.json').read_text())
    samples=json.loads((OLD/'samples.json').read_text())['samples']+json.loads((OLD/'extension_samples.json').read_text())['samples']
    pair=[1,4];terms=next(row['mixed_polynomial_terms']for row in source['profiles']if row['modes']==pair)
    rows=[r for r in samples if r['modes']==pair];train=[r for r in rows if not r['held_out']]
    def separable(q):return diagonal[1][0](q[:,0])+diagonal[4][0](q[:,1])
    q=np.array([r['q']for r in train]);energy=np.array([r['energy_cm']for r in train])
    model,audit=fit_rational_pair_interaction(q,energy-separable(q),terms)
    def potential(q):return separable(q)+model.evaluate(q)
    checks=[dict(q=r['q'],reference_cm=r['energy_cm'],error_cm=float(potential(np.array([r['q']]))[0]-r['energy_cm']))for r in rows if r['held_out']]
    maximum=max(abs(r['error_cm'])for r in checks)
    scan=np.stack(np.meshgrid(np.linspace(-12.,12.,241),np.linspace(-12.,12.,241),indexing='ij'),axis=-1).reshape(-1,2)
    values=potential(scan)
    fingerprints={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in
        [OLD/'samples.json',OLD/'extension_samples.json',OLD/'fit.json',DIAGONAL/'fit.json',Path(__file__),
         ROOT/'packages/matrix-dvr/src/matrix_dvr/rational_pair.py']}
    row=dict(modes=pair,family='quartic-jet matched parity-resolved rational interaction',fit=model.to_dict(),training=audit,
        held_out=checks,maximum_held_out_error_cm=maximum,held_out_used_in_coefficients=False,
        local_jet_preserved_through=4,axis_profiles_preserved=True,
        scan_domain=[-12.,12.],scan_step=.1,minimum_potential_cm=float(values.min()),
        pole_free_completion=True,qualified_energy_check=maximum<=10.,no_lower_remote_well_in_scan=values.min()>=-1e-6)
    identity=OUT/'identity.json'
    if identity.exists() and json.loads(identity.read_text())!=fingerprints:
        raise ValueError('Refit source changed; preserve completed spectra and select a new output directory')
    identity.write_text(json.dumps(fingerprints,indent=2)+'\n')
    save(OUT/'fit.json',dict(profiles=[row],threshold_cm=10.,new_PES_calls=0,
        caveat='withheld coefficient checks; functional-family revision follows earlier failed diagnostics, not a blind family-selection validation',
        source_sha256=fingerprints))
    print('ENERGY_CHECK',maximum,'MINIMUM',float(values.min()),flush=True)
    if maximum>10. or values.min()<-1e-6:raise ValueError('Energy or remote-potential gate failed')
    return [(pair,potential,model.evaluate)]


def spectra():
    guard()
    import qualify_ethane_mixed_tail as old
    diagonal=diagonal_profiles()
    old.OUT=OUT
    old.profiles=fit
    old.base.fitted_profiles=lambda:([diagonal[i]for i in sorted(diagonal)],[])
    old.spectra()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','spectra']);args=p.parse_args()
    {'fit':fit,'spectra':spectra}[args.stage]()
