"""Reproduce the molecular SATI qualification with canonical valence ESALCs.

Defaults: anthracene AH FC and p-terphenyl generalized VH FC/HT.
Use --ti and/or --td to calculate missing results; --recompute replaces them.
Full transition tables are local artifacts in ignored large/; tracked evidence
contains the absolute profile, sum rules, omitted strength and source hashes.
"""
from pathlib import Path
import sys,json,argparse,hashlib,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p.resolve()) for p in (ROOT/'packages').glob('*/src')]
from matrix_smith import build_vibronic_esalc_chart,audit_vibronic_torsion_retention
from matrix_trinity import harmonic_vibronic_ti,harmonic_vibronic_td
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,gaussian_esalc_vibronic_model
from matrix_trinity.vibronic_workflow import vibronic_json_value


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def save(path,result):
    arrays={k:result.pop(k) for k in ('wavenumbers_cm','density_au2_per_cm','times_fs','correlation')}
    for k,v in result.pop('components').items():arrays['correlation_'+k]=v
    for k,v in result.pop('component_densities_au2_per_cm').items():arrays['density_'+k]=v
    np.savez_compressed(path.with_suffix('.npz'),**arrays)
    path.write_text(json.dumps(vibronic_json_value(result),indent=2)+'\n')


def make_model(folder,name,potential):
    chart=build_vibronic_esalc_chart(folder/f'{name}.xyzin')
    initial=read_gaussian_vibronic_data(next((folder/'inputs').glob(f'{name}*S0-f.fchk')))
    final=read_gaussian_vibronic_data(next((folder/'inputs').glob(f'{name}*'+('S1-f.fchk' if potential=='AH' else 'S1FC-f.fchk'))))
    prop=read_gaussian_vibronic_data(next((folder/'inputs').glob(f'{name}*S1FC-f.fchk')))
    model,_=gaussian_esalc_vibronic_model(initial,final,chart,herzberg_teller=name=='p-terphenyl',property_data=prop)
    model.provenance['torsion_retention']=audit_vibronic_torsion_retention(chart)
    return model


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--ti',action='store_true');parser.add_argument('--td',action='store_true')
    parser.add_argument('--recompute',action='store_true');parser.add_argument('--target-fraction',type=float,default=.986)
    parser.add_argument('--case',action='append',choices=['anthracene:AH','p-terphenyl:VH','p-terphenyl:AH'])
    args=parser.parse_args();folder=Path(__file__).parent;(folder/'large').mkdir(exist_ok=True)
    for case in args.case or ['anthracene:AH','p-terphenyl:VH']:
        name,potential=case.split(':');model=make_model(folder,name,potential);stem=f'{name}_ESALC_{potential}'
        model_path=folder/f'{stem}_model.npz'
        if args.recompute or not model_path.exists():
            np.savez(model_path,wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,J=model.mode_map,
                shift=model.final_shift_dimensionless,gap=model.electronic_gap_cm,mu=model.transition_dipole_au,gradient=model.transition_gradient_dimensionless_au)
        (folder/f'{stem}_model_provenance.json').write_text(json.dumps(vibronic_json_value(model.provenance),indent=2)+'\n')
        path=folder/f'{stem}_TI_production.json'
        if args.ti and (args.recompute or not path.exists()):
            started=time.perf_counter()
            result=harmonic_vibronic_ti(model,selection='adaptive',maximum_states=14000000,maximum_transitions=14000000,
                maximum_integrals=18000000,target_fraction=args.target_fraction,selection_batch_size=4096,line_format='columns',workers=2)
            result['wall_seconds_compute']=time.perf_counter()-started
            full=folder/'large'/f'{stem}_TI_production.npz';np.savez_compressed(full,**result.pop('line_columns'));result.pop('lines')
            result['full_stick_file']=str(full.relative_to(folder));result['full_stick_file_sha256']=sha256(full)
            path.write_text(json.dumps(vibronic_json_value(result),indent=2)+'\n')
        if args.td:
            for temperature in (0.,300.):
                path=folder/f'{stem}_TD_{int(temperature)}K.json'
                if args.recompute or not path.exists():
                    result=harmonic_vibronic_td(model,time_step_fs=.125,time_points=4097,temperature_K=temperature,gaussian_sigma_cm=100.,workers=2)
                    result['calculation_controls']=dict(time_step_fs=.125,time_points=4097,gaussian_sigma_cm=100.)
                    save(path,result)
    print('Numerical data are unchanged unless explicitly calculated with --ti/--td.',flush=True)


if __name__=='__main__':main()
