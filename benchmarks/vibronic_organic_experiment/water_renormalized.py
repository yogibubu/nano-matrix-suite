"""Fixed-axis frequency-renormalized Gaussian baseline for archived water.

This is a model calculation with GDV fundamentals, not a Gaussian l718 run.
Geometry, normal axes, electronic gap and physical continuum operator stay
fixed; dimensionless displacement and operator derivatives are rescaled.
"""
from dataclasses import replace
from pathlib import Path
import argparse,importlib.util,json,socket,sys
import numpy as np
from matrix_sparks import harmonic_photoionization_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--helper',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--amplitudes',type=Path,required=True);p.add_argument('--vpt2-record',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    spec=importlib.util.spec_from_file_location('water_reference',a.helper);helper=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helper;spec.loader.exec_module(helper);helper.ROOT=a.data_root
    di,fi,ui,pi=helper.read('h2o_rdsd_jun');df,ff,uf,pf=helper.read('h2o_plus_rdsd_jun')
    model=helper.make_model(di,df,ui,uf);record=json.loads(a.vpt2_record.read_text())
    wi=np.asarray(record['gdv_total_anharmonic_frequencies_cm']['initial']);wf=np.asarray(record['gdv_total_anharmonic_frequencies_cm']['final'])
    adjusted=replace(model,initial_frequencies_cm=wi,final_frequencies_cm=wf,
        final_shift_dimensionless=model.final_shift_dimensionless*np.sqrt(wf/model.final_frequencies_cm))
    with np.load(a.amplitudes/'center.npz') as z:c=z['amplitudes'];energies=z['energies']
    h=np.stack([np.load(a.amplitudes/f'derivative-mode{i:02d}.npz')['first'] for i in range(1,4)],axis=-1)
    rows={}
    for name,m,gradient in [('harmonic',model,h),('frequency-renormalized',adjusted,h*np.sqrt(model.initial_frequencies_cm/wi))]:
        result=harmonic_photoionization_spectrum(m,c,gradient,electron_energies_hartree=energies,
            method='TI',maximum_final_quanta=4,maximum_class=3,workers=1)
        targets=[(0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,0,0)]
        ix=[int(np.flatnonzero(np.all(result['final_quanta']==t,axis=1))[0]) for t in targets]
        rows[name]=dict(final_quanta=targets,strengths=result['strengths'][...,ix],
            excitation_cm=result['wavenumbers_cm'][ix]-m.origin_cm)
    a.output.write_text(json.dumps(vibronic_json_value(dict(host=socket.getfqdn(),new_electronic_jobs=0,
        definition=__doc__,source_sha256=record['sources'],electron_energies_hartree=energies,results=rows)),indent=2)+'\n')
    print(a.output,flush=True)


if __name__=='__main__':main()
