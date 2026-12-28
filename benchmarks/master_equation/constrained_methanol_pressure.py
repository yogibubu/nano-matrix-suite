"""Replace tight-channel CRPs in the unchanged acquired Ar network.

The source request retains capture, density, collision kernel, reactant
normalization and electronic reference. Only the resolved tight flux changes.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import numpy as np
from matrix_kinetics.master_equation.xyzin import load_request,write_request
from matrix_kinetics.master_equation.workflow import run_request
from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp


def run(args):
    host=subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()
    if host!='Mac Studio di Vincenzo':raise RuntimeError('verified Mac Studio required')
    args.output.mkdir(parents=True,exist_ok=True)
    ch=np.load(args.flux_root/'methanol_CH_de2p5/statistical_spectra.npz')
    oh=np.load(args.flux_root/'methanol_OH_de2p5/statistical_spectra.npz')
    packet=pickle.loads(args.CH_input.read_bytes());d=packet['data'];beta=1.438776877/d['T']
    logD=d['logden']+np.log1p(packet['reactant_spectral_change'])+beta*d['origin']-d['logvolume']
    for method,reference in enumerate(('UHF','ROHF')):
        for step in (6.25,12.5):
            source=args.reference_root/reference/'molecular/output/master_equation/Stanton_adjusted_pressure'/f'de{step:g}_E20000_a200.xyzin'
            request=copy.deepcopy(load_request(source));label=f'{reference}_de{step:g}'
            target=args.output/(label+'.xyzin')
            request_logD=np.array(request['capture']['reactant_log_partition_per_cm3'])
            error=float(np.max(abs(request_logD-logD)))
            if error>1e-8:raise ValueError('reactant normalization differs from the frozen reference request')
            well=request['wells'][0];axis=np.array(well['energy_cm']);widths=np.array(well['width_cm'])
            values={'H2O+CH2OH':average_resolved_crp(ch['rotated_excitation_cm'],ch['rovibrational_cumulative_probability'][method],axis,widths,closed_below_support=True),
                    'H2O+CH3O':average_resolved_crp(oh['rotated_excitation_cm'],oh['rovibrational_cumulative_probability'][0],axis,widths,closed_below_support=True)}
            for channel in request['product_channels']:
                channel['crp']=values[channel['name']].tolist()
            request['execution']['checkpoint_directory']=str(args.output/('checkpoints_'+label))
            request['provenance'].update(tight_core='reaction-asymmetric, action-preserving two-branch IRC shear',
                source_request_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                reactant_normalization_maximum_log_difference=error,
                unchanged_sectors=['capture','complex density','reactant partition','collision model','electronic reference'],
                flux_owner='matrix_kinetics switched continuation and resident SAM/LAM/rotation statistical convolution')
            if not target.exists():shutil.copy2(source,target)
            write_request(target,request)
            request=load_request(target)
            result=run_request(request)
            result.update(reference=reference,grain_step_cm=step,compute_host=host,new_source_evaluations=0,
                input_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                reactant_normalization_maximum_log_difference=error)
            (args.output/(label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
            rows=[r for r in result['rows']if r['temperature_K']==298. and r['pressure_Pa']==1e5]
            print('ME COMPLETE',label,rows,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--flux-root',type=Path,required=True)
    p.add_argument('--reference-root',type=Path,required=True);p.add_argument('--CH-input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);run(p.parse_args())
