"""Reuse supplied force fields and standalone SATI for experimental organic spectra."""
from pathlib import Path
import argparse,json,socket,time
import numpy as np
from matrix_smith import build_vibronic_esalc_chart
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,gaussian_esalc_vibronic_model
from matrix_trinity.vibronic_native import write_native_operator_input,execute_prepared_native_harmonic
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    a=argparse.ArgumentParser();a.add_argument('inputs',type=Path);a.add_argument('output',type=Path);a.add_argument('--executable',type=Path,required=True);a.add_argument('--molecule',action='append',choices=['anthracene','p-terphenyl']);a.add_argument('--property-root',type=Path);args=a.parse_args()
    assert socket.getfqdn()=='oracle.sns.it','Compute host must be Oracle'
    args.output.mkdir(parents=True,exist_ok=True)
    report={'host':socket.getfqdn(),'temperature_K':300.,'Gaussian_sigma_cm':100.,'cases':{}}
    for name in args.molecule or ['anthracene','p-terphenyl']:
        chart=build_vibronic_esalc_chart(args.inputs/(name+'.xyzin'))
        left=read_gaussian_vibronic_data(next((args.inputs/'inputs').glob(name+'*S0-f.fchk')))
        right=read_gaussian_vibronic_data(next((args.inputs/'inputs').glob(name+'*S1-f.fchk')))
        fc=read_gaussian_vibronic_data(next((args.inputs/'inputs').glob(name+'*S1FC-f.fchk')))
        for kind in ['absorption','emission']:
            case=name+'-'+kind;folder=args.output/case;folder.mkdir(exist_ok=True)
            finished=folder/'summary.json'
            if finished.exists():
                try:report['cases'][case]=json.loads(finished.read_text());continue
                except json.JSONDecodeError:pass
            prop=fc if kind=='absorption' else right
            if args.property_root is not None:
                state='S0' if kind=='absorption' else 'S1'
                prop=read_gaussian_vibronic_data(args.property_root/('anthracene_'+state+'_FCHT')/('anthracene_'+state+'_FCHT.fchk'))
            electronic=prop['electronic']
            ht=(name=='p-terphenyl' or args.property_root is not None) and electronic is not None and electronic['electric_gradient_cartesian'] is not None and electronic['derivative_zero_cartesian_columns']==0
            if args.property_root is not None and not ht:raise ValueError('Newly acquired FC/HT properties must contain complete derivatives')
            started=time.perf_counter()
            model,_=gaussian_esalc_vibronic_model(left,right,chart,herzberg_teller=ht,property_data=prop)
            model.provenance.update(vibronic_json_value(model.provenance))
            np.savez(folder/'model.npz',wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,J=model.mode_map,shift=model.final_shift_dimensionless,gap=model.electronic_gap_cm,mu=model.transition_dipole_au,gradient=model.transition_gradient_dimensionless_au)
            results={}
            for label,step,points in [('base',.25,4097),('fine',.125,8193)]:
                path=folder/(label+'.dat');prefix=folder/label
                if (folder/(label+'-result.json')).exists():
                    results[label]=json.loads((folder/(label+'-result.json')).read_text());continue
                write_native_operator_input(model,path,model.transition_dipole_au,np.eye(3)[None],gradients=model.transition_gradient_dimensionless_au,kind=kind,method='TD',temperature_K=300.,time_step_fs=step,time_points=points,fft_padding_factor=4,lower_cm=14000.,upper_cm=52000.,grain_cm=2.,gaussian_sigma_cm=100.)
                results[label]=execute_prepared_native_harmonic(path,prefix,executable=args.executable,blas_threads=1)
            coarse=np.loadtxt(folder/'base-spectrum.tsv',skiprows=1);fine=np.loadtxt(folder/'fine-spectrum.tsv',skiprows=1)
            relative=float(np.max(abs(coarse[:,1]-fine[:,1]))/np.max(abs(fine[:,1])))
            row=dict(kind=kind,nuclear_model='AH-like relaxed local ESALC fields at the two minima',operator='FC+HT' if ht else 'FC',mode_count=len(model.initial_frequencies_cm),origin_cm=model.origin_cm,time_step_peak_difference=relative,wall_seconds=time.perf_counter()-started,property_checkpoint=prop['path'],provenance=vibronic_json_value(model.provenance),execution=results)
            row=vibronic_json_value(row)
            temporary=finished.with_suffix('.tmp');temporary.write_text(json.dumps(row,indent=2)+'\n');temporary.replace(finished);report['cases'][case]=row
            print(case,row['operator'],row['origin_cm'],relative,flush=True)
    (args.output/'summary.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')


if __name__=='__main__':main()
