"""Ethane rates with diagonal Fourier/DVR levels followed along the IRC.

Reuse all acquired SAM fields, WL weights, reactant sums and quantum rotation.
No source PES calls. Every LAM channel uses the shared SCT/SCTST continuation;
the resulting fluxes enter the existing SAM-tail and rotation statistical owner.
"""
import argparse,hashlib,json,pickle,socket,time
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.integrate import simpson
from scipy.special import logsumexp
import recalculate_ethane_local_torsion_rates as frozen
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from matrix_trinity.diagonal_lam_path import DiagonalFourierLAMPath
from matrix_kinetics.rates import HC_OVER_KB_CM_K

ROOT=frozen.ROOT
ANCHORS=ROOT/'docs/reports/ethane_five_anchor_fourier_20261027'
OUT=ROOT/'docs/reports/ethane_diagonal_lam_rates_20261027'


def prepare(d,basis_size):
    report=json.loads((ANCHORS/'five_anchor_results.json').read_text())
    if not report['complete']:raise ValueError('incomplete approved angular acquisition')
    ts=json.loads((frozen.OUT/'TS_torsion.json').read_text())
    rows=[]
    for r in report['points']:
        fit=r['fit'];c=np.zeros(13);c[0]=fit['constant_hartree']*frozen.CM
        for n,a,b in zip(fit['harmonics'],fit['cosine_coefficients_hartree'],fit['sine_coefficients_hartree']):
            c[2*n-1]=a*frozen.CM;c[2*n]=b*frozen.CM
        rows.append((r['arc_A_sqrt_amu'],c,r['inertia_amu_A2']))
    ts_coefficients=np.array(ts['coefficients'])
    # The archived TS owner sets its fitted angular minimum to zero before
    # solving the DVR. Preserve that exact energy convention, including the
    # sub-milliwavenumber offset of its phase-flexible Fourier fit.
    archived_ts=np.load(frozen.OUT/'TS_torsion.npz')
    ts_coefficients[0]-=float(np.min(archived_ts['generated_potential_cm']))
    rows.append((0.,ts_coefficients,ts['moment_amu_A2']))
    rows.sort(key=lambda r:r[0])
    model=DiagonalFourierLAMPath([r[0] for r in rows],[r[1] for r in rows],[r[2] for r in rows])
    arcs=d['path'].arc_bohr_sqrt_amu*.529177210903
    packets=[model.spectrum(float(s),basis_size=basis_size,boundary_model='constant') for s in arcs]
    levels=np.array([p['levels_cm'] for p in packets]);center=int(np.argmin(abs(arcs)))
    if abs(arcs[center])>1e-10:raise ValueError('saddle path node missing')
    old=np.load(frozen.OUT/'TS_torsion.npz')['levels_cm']
    if (abs(levels[center,0]-old[0])>1e-6 or
        max(abs(np.expm1(logsumexp(-HC_OVER_KB_CM_K/d['T'][:,None]*levels[center],axis=1)
            -logsumexp(-HC_OVER_KB_CM_K/d['T'][:,None]*old,axis=1))))>.001):
        raise ValueError('interpolated saddle Fourier spectrum does not reproduce the frozen reference')
    return arcs,levels,dict(anchors=[r[0] for r in rows],
        constant_boundary_nodes=[float(s) for s,p in zip(arcs,packets) if p['constant_boundary_model_used']],
        path_interpolation='PCHIP Fourier coefficients and log physical inertia',
        angular_fit_error_cm=max(r['independent_check_error_cm'] for r in report['points']),
        boundary_model='nearest acquired Fourier potential and inertia held constant outside [-0.50,+0.50]',
        diagonal_adiabatic_approximation=True,off_diagonal_LAM_couplings=False)


def thermal(table,E,d):
    beta=HC_OVER_KB_CM_K/d['T'];exc=E-d['origin']
    return np.stack([simpson(table*np.exp(-b*exc),x=exc,axis=2) for b in beta],axis=-1)


def cached_inputs():
    """Resume identical completed preparation without repeating occupation work."""
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[Path(frozen.__file__),ROOT/'benchmarks/clary_tunneling/compute_reference_lam_rates.py',
        frozen.OUT/'TS_local_normal_form.pickle',frozen.OUT/'frozen_WL_measure.npz',
        frozen.OUT/'reactant_statistics.json',frozen.OUT/'TS_torsion.npz',
        frozen.OUT/'reference_preparation.json',frozen.old.OUT/'TS_quantum_rotation.npz',
        *sorted((frozen.OUT/'path_fields').glob('*.npz'))]
    fingerprint=hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()
    target=OUT/'prepared_inputs.pickle'
    if target.exists():
        value=pickle.loads(target.read_bytes())
        if value['fingerprint']==fingerprint:return value['inputs']
    inputs=frozen.inputs()
    target.write_bytes(pickle.dumps(dict(fingerprint=fingerprint,inputs=inputs)))
    return inputs


def run(*,de=10.,subdivisions=4,basis_size=121,frozen_path=False):
    if socket.gethostname() not in {'Mac.homenet.telecomitalia.it','oracle.sns.it'}:
        raise RuntimeError('verified Mac Studio or Oracle required')
    started=time.perf_counter();d,domain,source=cached_inputs()
    label=('frozen' if frozen_path else 'diagonal')+f'_b{basis_size}_de{de:g}_s{subdivisions}'
    directory=OUT/label;directory.mkdir(parents=True,exist_ok=True)
    arcs,levels,diagnostics=prepare(d,basis_size)
    center=int(np.argmin(abs(arcs)));saddle=levels[center].copy();lam0=float(saddle[0])
    if frozen_path:levels=np.broadcast_to(saddle,levels.shape).copy()
    packet=np.load(d.get('baseline_spectra_path',frozen.OUT/'channel_probabilities.npz'))
    baseline=thermal(packet['probabilities'],packet['energies_cm'],d)
    bare=dict(d);bare['extra_spectral_sectors']=[]
    total=np.zeros_like(baseline);remaining=[]
    # Unit-transmission upper bounds include every supplied LAM state,
    # every SAM occupation and its positive matched reservoir, through the
    # SAME statistical owner. This permits an a priori 0.1% truncation test.
    beta=HC_OVER_KB_CM_K/d['T']
    for j in range(len(saddle)):
        values=d['values']+levels[:,j,None]-lam0
        floor=np.maximum(np.maximum(values[0],values[-1]),d['R0'])
        upper=np.exp(-beta[None,:]*(floor[:,None]-d['origin']))/beta
        bound=complete_statistics(bare,packet['energies_cm'],packet['probabilities'][:,:1],
            save_spectra=False,thermal_integrals=upper[:,None,:])['rates'][0]/3.
        remaining.append(bound)
    bounds=np.array(remaining);completed=[]
    for j in range(len(saddle)):
        values=d['values']+levels[:,j,None]-lam0
        identity=hashlib.sha256(values.tobytes()+np.asarray([de,subdivisions,saddle[j]]).tobytes()
            +Path(__file__).read_bytes()+d['weights'].tobytes()
            +np.asarray(d['A']).tobytes()+np.asarray(d['B']).tobytes()+np.asarray(d['C']).tobytes()
            +np.asarray(d['path'].effective_mass_ratio).tobytes()
            +np.asarray([d['R0'],d['origin']]).tobytes()+d['logden'].tobytes()).hexdigest()
        cache=directory/f'channel_{j:03d}.npz'
        if cache.exists():
            data=np.load(cache)
            if str(data['fingerprint'])!=identity:raise ValueError('LAM channel checkpoint identity differs')
            contribution=data['thermal']
        else:
            excitation=float(saddle[j]-lam0)
            if frozen_path:
                # Exact separable limit, also the independent validation of
                # explicit LAM summation against the existing DVR convolution.
                contribution=baseline*np.exp(-beta*excitation)[None,None,:]
            else:
                current=dict(d,case=f'ethane_LAM_{j}',values=values,
                    A=d['A']+excitation,path=replace(d['path'],adiabatic_potential_cm=values[:,0]),
                    wagner=np.zeros((len(d['states']),len(np.arange(d['energies'][0],d['energies'][-1]+de/2,de)))))
                E,table,_=compute_spectra(current,de=de,subdivisions=subdivisions)
                contribution=thermal(table,E,current)
                # Wagner is a stationary-point comparator. Retain the original
                # author construction and TS torsional spectral convolution.
                contribution[:,2]=baseline[:,2]*np.exp(-beta*excitation)[None,:]
            np.savez_compressed(cache,thermal=contribution,fingerprint=identity)
        total+=contribution/3.;completed.append(j)
        result=complete_statistics(bare,packet['energies_cm'],packet['probabilities'],
            save_spectra=False,thermal_integrals=total)
        remainder=bounds[j+1:].sum(axis=0)
        relative=remainder/np.min(result['rates'],axis=0)
        frozen.save(directory/'progress.json',dict(completed_LAM_channels=len(completed),
            finite_DVR_channels=len(saddle),remaining_unit_transmission_rate_bound=remainder,
            relative_bound=relative,rates=result['rates'],temperatures_K=d['T']))
        print('LAM_CHANNEL_COMPLETE',j,'remaining_relative_bound',max(relative),flush=True)
        if max(relative)<.001:break
    previous=json.loads((frozen.OUT/'rates.json').read_text())
    result.update(names=frozen.NAMES,temperatures_K=d['T'],units=d['units'],
        relative_change_from_frozen_TS_DVR=result['rates']/np.asarray(previous['raw_rates'])-1,
        source='original analytic C2H6H-rev2019 PES; existing local SAM fields',
        source_DOI='10.1039/D0CP02238A',diagnostics=diagnostics,
        occupation_domain=domain,completed_LAM_channels=len(completed),finite_DVR_basis_size=basis_size,
        omitted_finite_DVR_rate_upper_bound=remainder,
        omitted_finite_DVR_relative_upper_bound=relative,
        LAM_symmetry_divisor_once=3,reactant_statistics_unchanged=True,
        source_PES_calls=0,new_Hessians=0,new_IRC_geometries=0,new_angular_observations=0,
        frozen_path_control=frozen_path,Wagner='original author TS-only comparator unchanged',
        elapsed_seconds=time.perf_counter()-started)
    frozen.save(directory/'rates.json',result)
    import csv
    with (directory/'rates.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['T_K',*frozen.NAMES])
        for t,values in zip(d['T'],result['rates'].T):w.writerow([t,*values])
    print('DIAGONAL_LAM_RATES',label,result['rates'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--de',type=float,default=10.)
    p.add_argument('--subdivisions',type=int,default=4);p.add_argument('--basis-size',type=int,default=121)
    p.add_argument('--frozen-path',action='store_true');a=p.parse_args()
    run(de=a.de,subdivisions=a.subdivisions,basis_size=a.basis_size,frozen_path=a.frozen_path)
