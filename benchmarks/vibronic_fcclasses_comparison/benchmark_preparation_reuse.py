"""Bounded 27-mode reuse qualification; compute-host-only, frozen electronic data."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
from matrix_trinity import NativePreparationCache
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_trinity.vibronic_workflow import vibronic_json_value

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    parser=argparse.ArgumentParser();parser.add_argument('--native-executable',required=True)
    parser.add_argument('--output',default='preparation-reuse-27mode-v1');args=parser.parse_args()
    if Path(args.output).name!=args.output:raise ValueError('Named output required')
    out=ROOT/args.output;out.mkdir(exist_ok=True)
    z=np.load(ROOT/'pyrone-S2-FCHT/model.npz')
    m=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    native=dict(backend='cpp',native_executable=args.native_executable)
    rows=[]
    for method in ('TI','TD'):
        cache=NativePreparationCache();controls=(dict(maximum_final_quanta=4,maximum_class=3,
            maximum_states=100000,maximum_transitions=100000,maximum_integrals=500000,
            minimum_strength_au2=1e-25,line_format='columns',workers=1) if method=='TI' else
            dict(time_step_fs=.25,time_points=32769,workers=1))
        function=harmonic_vibronic_ti if method=='TI' else harmonic_vibronic_td
        for index in range(3):
            model=(replace(m,transition_dipole_au=m.transition_dipole_au*(1+.1*index),
                transition_gradient_dimensionless_au=m.transition_gradient_dimensionless_au*(1+.05*index)) if method=='TI' else m)
            request={**controls,**(dict(gaussian_sigma_cm=50.+25*index,lorentz_hwhm_cm=10.*index) if method=='TD' else {})}
            start=perf_counter();actual=function(model,preparation_cache=cache,**request,**native);cached_time=perf_counter()-start
            start=perf_counter();reference=function(model,**request,**native);cold_time=perf_counter()-start
            if method=='TI':
                observed=actual['line_columns'];expected=reference['line_columns']
                for key in ('initial_quanta','final_quanta'):np.testing.assert_array_equal(observed[key],expected[key])
                error=float(max(abs(observed['weighted_strength_au2']-expected['weighted_strength_au2']),default=0.))
                if error>3e-13:raise RuntimeError('Reuse changes finite TI strengths')
                count=len(observed['wavenumber_cm'])
            else:
                error=float(max(abs(actual['density_au2_per_cm']-reference['density_au2_per_cm'])))
                if error>3e-13:raise RuntimeError('Reuse changes the TD profile')
                count=len(actual['wavenumbers_cm'])
            rows.append(dict(method=method,request=index+1,cache_including_first_preparation_seconds=cached_time,
                uncached_seconds=cold_time,maximum_absolute_strength_or_density_error=error,
                output_rows=count,cache=cache.snapshot()))
    (out/'result.json').write_text(json.dumps(vibronic_json_value(dict(host=socket.getfqdn(),rows=rows,
        scope='Same general 27-mode kernels; TI changes operator coefficients and TD changes only widths; first cache fill included separately',
        threads=1,new_electronic_jobs=0)),indent=2)+'\n')
    print((out/'result.json').read_text())


if __name__=='__main__':main()
