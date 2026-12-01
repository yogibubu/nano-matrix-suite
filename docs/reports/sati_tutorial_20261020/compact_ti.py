"""Retain full positive strength in a compact profile and exact TI/TD audit."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p.resolve()) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,PHASE_PER_CM_FS
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation


def compact(folder,stem):
    path=folder/f'{stem}.json';metadata=json.loads(path.read_text())
    full=folder/f'{stem}.npz';large=folder/'large'/full.name
    if full.exists():full.replace(large)
    a=np.load(large);energy=a['wavenumber_cm'];strength=a['weighted_strength_au2']
    step=2.;lower=np.floor(energy.min()/step)*step-1200.;upper=np.ceil(energy.max()/step)*step+1200.
    axis=np.arange(lower,upper+step,step);location=(energy-lower)/step;index=location.astype(np.int64);fraction=location-index
    histogram=np.bincount(index,weights=strength*(1-fraction),minlength=len(axis))
    histogram+=np.bincount(index+1,weights=strength*fraction,minlength=len(axis))[:len(axis)]
    profile=gaussian_filter1d(histogram/step,100./step,mode='constant',truncate=10.)
    times=np.array([0.,.5,1.,2.,5.,10.,20.,50.]);correlation=np.zeros(len(times),complex)
    for start in range(0,len(energy),65536):
        correlation+=strength[start:start+65536]@np.exp(-1j*energy[start:start+65536,None]*(PHASE_PER_CM_FS*times[None,:]))
    model_file=stem.replace('_TI_production','_model')+'.npz';m=np.load(folder/model_file)
    model=HarmonicVibronicModel(m['wi'],m['wf'],m['J'],m['shift'],float(m['gap']),m['mu'],m['gradient'])
    exact=harmonic_vibronic_correlation(model,times,temperature_K=metadata['temperature_K'],workers=2)['correlation']
    difference=float(np.max(abs(correlation-exact)));bound=metadata['diagnostics']['omitted_strength_bound_au2']
    if difference>bound+1e-7:raise RuntimeError('independent TI/TD comparison exceeds positive omitted-strength bound')
    np.savez_compressed(folder/f'{stem}_profile.npz',wavenumbers_cm=axis,density_au2_per_cm=profile,
        times_fs=times,TI_correlation=correlation,TD_correlation=exact)
    h=hashlib.sha256()
    with large.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    metadata.update(full_stick_file=str(large.relative_to(folder)),full_stick_file_sha256=h.hexdigest(),
        TI_TD_maximum_correlation_difference=difference,TI_TD_omission_bound=bound,
        profile_grid_step_cm=step,gaussian_sigma_cm=100.,profile_strength_au2=float(profile.sum()*step),
        profile_note='linear deposition followed by Gaussian convolution; full absolute strength retained; no normalization')
    path.write_text(json.dumps(metadata,indent=2)+'\n')
    print(stem,len(energy),metadata['diagnostics']['captured_fraction'],'TI/TD',difference,bound,flush=True)


if __name__=='__main__':
    folder=Path(__file__).parent;(folder/'large').mkdir(exist_ok=True)
    for stem in sys.argv[1:]:compact(folder,stem)
