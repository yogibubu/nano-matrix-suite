"""Correlated prefix and bootstrap checks on completed UV packet samples."""
from pathlib import Path
import argparse,json,platform,time
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comparison',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--compute-host',required=True)
    p.add_argument('--profiles-directory',type=Path);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    start=time.perf_counter();a.output.mkdir(parents=True,exist_ok=True)
    report=json.loads((a.comparison/'collisions/report.json').read_text());width=report['cold_absorption']['common_Gaussian_contour_FWHM_cm']
    rows=[];rng=np.random.default_rng(20261026)
    folder=a.profiles_directory or a.comparison/'profiles'
    energies=sorted(float(path.name[1:]) for path in folder.glob('E*') if (path/'profiles.npz').exists() and float(path.name[1:])>0)
    for energy in energies:
        with np.load(folder/f'E{energy:g}/profiles.npz') as z:raw=z['sample_histograms'];grid=z['grid_cm'];strata=z['sample_strata'] if 'sample_strata' in z else np.zeros(len(raw),int)
        x=np.arange(-400.,400.5,.5);kernel=np.sinc(x/(10/.8858929414))**2;kernel/=kernel.sum()
        profiles=fftconvolve(raw,kernel[None,None,:],mode='same',axes=-1)
        profiles=gaussian_filter1d(profiles,width/np.sqrt(8*np.log(2))/.5,axis=-1)
        weights=np.zeros((500,len(raw)))
        for group in np.unique(strata):
            ix=np.flatnonzero(strata==group)
            weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=500)/len(raw)
        boot=(weights@profiles.reshape(len(raw),-1)).reshape(-1,2,len(grid))
        intensity=raw.sum(2);eff=intensity.sum(0)**2/(intensity**2).sum(0)
        row=dict(energy_cm=energy,samples=len(raw),bootstrap_strata=len(np.unique(strata)),models={})
        for m,name in enumerate(('M+E','M')):
            peak=grid[np.argmax(boot[:,m],axis=1)];total=boot[:,m].sum(1)
            centroid=np.divide(boot[:,m]@grid,total,out=np.full(len(total),np.nan),where=total>0)
            row['models'][name]=dict(effective_intensity_sample_count=float(eff[m]),
                peak_bootstrap_interval_95_cm=np.percentile(peak,[2.5,97.5]).tolist(),
                centroid_bootstrap_interval_95_cm=np.nanpercentile(centroid,[2.5,97.5]).tolist(),
                prefix_peaks_cm={str(n):float(grid[np.argmax(profiles[:n,m].mean(0))]) for n in (16,32,64) if n<=len(raw) and len(np.unique(strata))==1},
                maximum_sample_intensity_fraction=float(intensity[:,m].max()/intensity[:,m].sum()))
        rows.append(row)
    out=dict(host=platform.node(),seconds=time.perf_counter()-start,records=rows,
        scope='Conditional bootstrap on the existing resampled packet ensemble; excludes finite proposal-pool bias, force-field errors and packet closure. No new electronic jobs or moment acquisitions.')
    (a.output/'report.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
