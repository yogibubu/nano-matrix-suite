"""Band-directed TI pilots with unchanged full-model E1/M1 amplitudes.

The TD reference and every TI profile use the same Gaussian width and band
edges. Window areas include Gaussian tails, not only sticks inside the band.
Area ratios are empirical comparisons, not new omission certificates.
"""
import argparse
import json
from pathlib import Path
import socket
import time
import numpy as np
from scipy.special import ndtr
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


BANDS=[(30000.,33000.),(33000.,36000.),(36000.,39000.),(39000.,42000.),(28000.,46000.)]


def band_areas(x,strengths,sigma=100.):
    return np.array([strengths@(ndtr((hi-x)/sigma)-ndtr((lo-x)/sigma)) for lo,hi in BANDS])


def td_areas(z):
    x=z['wavenumbers_cm'];y=z['densities']
    out=[]
    for lo,hi in BANDS:
        inside=(x>lo)&(x<hi);xx=np.r_[lo,x[inside],hi]
        yy=np.array([np.interp(xx,x,row) for row in y])
        out.append(np.trapezoid(yy,xx,axis=1))
    return np.array(out)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('executable',type=Path);p.add_argument('--bias',type=float,default=.0005)
    p.add_argument('--balanced',action='store_true');p.add_argument('--transitions',type=int,default=500000)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    z=np.load(a.root/'ecd/model.npz');td=np.load(a.root/'ecd/zero-FCHT.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['electric'],z['electric_gradient'])
    weights=None
    if a.balanced:weights=np.r_[np.full(3,1/td['sum_rules'][0]),np.full(3,1/td['sum_rules'][1])]
    out=a.root/'band-selection-20261102'/f'bias{a.bias:g}-balanced{int(a.balanced)}'
    out.mkdir(parents=True,exist_ok=True)
    path=out/'checkpoint';start=time.perf_counter()
    result=harmonic_circular_spectrum(model,z['electric'],z['magnetic'],
        electric_gradient=z['electric_gradient'],magnetic_gradient=z['magnetic_gradient'],
        method='TI',selection='adaptive',selection_proposal='operator_c2',target_fraction=.99,
        temperature_K=0.,maximum_transitions=a.transitions,maximum_states=a.transitions,
        maximum_integrals=4*a.transitions,checkpoint_path=path,resume=path.exists(),
        checkpoint_interval_seconds=30.,backend='cpp',native_executable=a.executable,
        selection_energy_bias_per_cm=a.bias,selection_channel_weights=weights)
    elapsed=time.perf_counter()-start;areas=band_areas(result['wavenumbers_cm'],result['strengths']);ref=td_areas(td)
    report=dict(schema='sati.camphor.band_selection.v1',host=socket.getfqdn(),bias_per_cm=a.bias,
        balanced=a.balanced,budget=a.transitions,wall_seconds=elapsed,bands_cm=BANDS,
        gaussian_sigma_cm=100.,temperature_K=0.,ti_band_areas=areas,td_band_areas=ref,
        ti_over_td_band_areas=areas/ref,diagnostics=result['diagnostics'],
        signed_strengths_clipped=False,physical_strengths_reweighted=False,
        empirical_window_comparison_is_omission_certificate=False)
    (out/f'result-{a.transitions}.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
    np.savez_compressed(out/f'lines-{a.transitions}.npz',wavenumbers_cm=result['wavenumbers_cm'],strengths=result['strengths'])
    print(json.dumps(vibronic_json_value(report),indent=2),flush=True)


if __name__=='__main__':main()
