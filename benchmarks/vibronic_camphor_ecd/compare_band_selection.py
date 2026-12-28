"""Compare cached TI pilots to the same unrenormalized zero-K TD reference."""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from refine_band_ti import band_areas,td_areas
from matrix_trinity.vibronic_workflow import vibronic_json_value


def profile(x,s,grid,sigma=100.):
    # Bounded workspace; exact Gaussian values at the stored comparison nodes.
    out=np.zeros((len(s),len(grid)))
    for start in range(0,len(x),4096):
        stop=start+4096
        gaussian=np.exp(-.5*((x[start:stop,None]-grid)/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
        out+=s[:,start:stop]@gaussian
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    out=a.root/'band-selection-20261102';td=np.load(a.root/'ecd/zero-FCHT.npz');refareas=td_areas(td)
    grid=np.arange(30000.,33000.1,50.)
    reference=np.array([np.interp(grid,td['wavenumbers_cm'],row) for row in td['densities']])
    files=sorted(out.glob('bias*/lines-*.npz'))
    files.append(a.root/'ti-refinement/production-operator_c2/lines-5000000.npz')
    report=dict(schema='sati.camphor.band_selection_comparison.v1',host=socket.getfqdn(),
        temperature_K=0.,gaussian_sigma_cm=100.,band_cm=[30000.,33000.],profile_grid_step_cm=50.,cases={})
    profiles={'wavenumbers_cm':grid,'td':reference}
    for path in files:
        z=np.load(path);x=z['wavenumbers_cm'];s=z['strengths'];areas=band_areas(x,s);y=profile(x,s,grid)
        label=path.parent.name+'-'+path.stem
        report['cases'][label]=dict(transitions=len(x),ti_band_areas=areas,
            ti_over_td_band_areas=areas/refareas,
            low_band_profile_relative_peak_error=np.max(abs(y-reference),axis=1)/np.max(abs(reference),axis=1),
            low_band_profile_relative_L1_error=np.trapezoid(abs(y-reference),grid,axis=1)/np.trapezoid(abs(reference),grid,axis=1))
        profiles[label]=y
    np.savez_compressed(out/'profiles.npz',**profiles)
    (out/'comparison.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
    print(json.dumps(vibronic_json_value(report),indent=2),flush=True)


if __name__=='__main__':main()
