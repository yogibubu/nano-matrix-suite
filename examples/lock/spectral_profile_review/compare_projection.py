"""Bounded same-objective comparison of joint and projected native profile fits."""
from pathlib import Path
from copy import deepcopy
import argparse
import json
import statistics
import time
from unittest.mock import patch
import numpy as np
from matrix_rovib import read_lam_rotation_surface,fit_native_spectral_profile
from matrix_rovib.spectral_profile import _NativeLines


def compare(surface,configuration,*,repeats=3):
    if not isinstance(repeats,int) or isinstance(repeats,bool) or not 1<=repeats<=10:
        raise ValueError('choose one to ten bounded timing repeats')
    records={};results={}
    for projected,name in [(False,'joint'),(True,'projected')]:
        config=deepcopy(configuration);config['variable_projection']=projected
        fit_native_spectral_profile(surface,config) # remove import/cache warmup from timing
        timings=[];counts=[]
        for _ in range(repeats):
            points=set();original=_NativeLines.evaluate
            def counted(model,values):
                points.add(np.asarray(values,dtype=float).tobytes())
                return original(model,values)
            with patch.object(_NativeLines,'evaluate',counted):
                start=time.perf_counter();result=fit_native_spectral_profile(surface,config)
                timings.append(time.perf_counter()-start)
            counts.append(len(points));results[name]=result
        records[name]=dict(success=result['success'],median_seconds=statistics.median(timings),
            timing_repeats_seconds=timings,distinct_native_parameter_points=counts,
            nonlinear_dimension=result['fit']['variable_projection']['nonlinear_dimension'],
            full_dimension=len(result['fit']['values']),chi_square=result['fit']['chi_square'],
            parameter_values=result['parameters'])
    a=results['joint'];b=results['projected']
    return dict(schema='matrix.lock.profile_projection_comparison.v1',fits=records,
        maximum_parameter_difference=float(np.max(abs(np.asarray(a['fit']['values'])-b['fit']['values']))),
        maximum_channel_prediction_difference=float(np.max(abs(np.array([c['calculated'] for c in a['channels']])-np.array([c['calculated'] for c in b['channels']])))),
        maximum_covariance_difference=float(np.max(abs(np.asarray(a['fit']['parameter_covariance']['matrix'])-b['fit']['parameter_covariance']['matrix']))),
        maximum_standardized_covariance_difference=float(np.max(abs(np.asarray(a['fit']['parameter_covariance']['matrix'])-b['fit']['parameter_covariance']['matrix'])/np.sqrt(np.outer(np.diag(a['fit']['parameter_covariance']['matrix']),np.diag(a['fit']['parameter_covariance']['matrix']))))),
        median_time_ratio_joint_over_projected=records['joint']['median_seconds']/records['projected']['median_seconds'],
        scope='bounded synthetic benchmark; same input, supplied noise scale and stationarity tolerances; no universal speedup or global-optimality claim')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface',type=Path,required=True)
    parser.add_argument('--configuration',type=Path,default=Path(__file__).with_name('profile.json'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=compare(read_lam_rotation_surface(args.surface),json.loads(args.configuration.read_text()))
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
