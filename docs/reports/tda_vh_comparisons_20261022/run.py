"""Frozen FAST_XTB curvature transfer, controlled VH/VG, and FC/HT audit."""
from pathlib import Path
from dataclasses import replace
import argparse,hashlib,json,os,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
SATI=Path(os.environ['SATI_SOURCE']);sys.path[:0]=[str(SATI/'packages'/p/'src') for p in ('matrix-trinity','matrix-gf')]
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState,harmonic_vibronic_from_esalc
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_workflow import vibronic_json_value
p=argparse.ArgumentParser();p.add_argument('--environment',choices=['vacuum','water'],required=True);args=p.parse_args()
ENV=args.environment;DEST=OUT/ENV;DEST.mkdir(exist_ok=True)
REF=ROOT/'docs/reports/tda_vh_case_audit_20261022/pyrazine'/ENV
f=dict(np.load(REF/'root_1.npz'));electronic=np.load(REF/'electronic.npz');xyz=f['coordinates_bohr'];Q=f['Q'];n=Q.shape[1]
atoms=tuple(s.split()[0] for s in (REF/'geometry.xyz').read_text().splitlines()[2:]);masses=np.array([{'C':12.,'N':14.00307400443,'H':1.00782503223}[a] for a in atoms]);mass=np.repeat(masses,3)
assert np.max(abs(Q.T@(mass[:,None]*Q)-np.eye(n)))<1e-12
fields=np.load(DEST/'force_fields.npz');scaled={'S0':fields['F0_scaled'],'S1':fields['F1_scaled']}

def save(path,result):
    arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)};metadata={k:v for k,v in result.items() if k not in arrays}
    for key in ('line_columns','components','component_densities_au2_per_cm'):
        for k,v in metadata.pop(key,{}).items():arrays[key+'_'+k]=v
    np.savez_compressed(str(path)+'.npz',**arrays);Path(str(path)+'.json').write_text(json.dumps(vibronic_json_value(metadata),indent=2)+'\n')
posterior=json.loads((REF/'calibration.json').read_text())['posterior_spectrum_offset_ev']
models={}
for scaling in ('raw','scaled'):
    F0=f['F0'] if scaling=='raw' else scaled['S0'];F1=f['F1'] if scaling=='raw' else scaled['S1']
    ident=hashlib.sha256(Q.tobytes()).hexdigest()
    initial=ESALCHarmonicState(F0,np.eye(n),np.zeros(n),ident,label='S0 '+scaling)
    final=ESALCHarmonicState(F1,np.eye(n),np.zeros(n),ident,gradient_hartree=f['gradient'],label='S1 '+scaling)
    for pes in ('VH','VG'):
        tag=scaling+'_'+pes;d=DEST/tag;d.mkdir(exist_ok=True)
        model=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=float(f['gap_hartree'])*219474.6313705,
            transition_dipole_au=f['mu'],transition_gradient_esalc_au=f['dmu'],pes_model=pes)
        model=replace(model,electronic_gap_cm=model.electronic_gap_cm+posterior*8065.54393734921,
            provenance={**model.provenance,'posterior_spectrum_offset_ev':posterior,'curvature_scaling':scaling,
                'scope':'frozen local harmonic correction only; S0 descriptors shared across states, no electronic derivative or optimizer changed'})
        np.savez_compressed(d/'model.npz',wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,J=model.mode_map,
            shift=model.final_shift_dimensionless,mu=model.transition_dipole_au,dmu=model.transition_gradient_dimensionless_au,
            relaxed_gap_cm=model.electronic_gap_cm,origin_cm=model.origin_cm,
            vertical_gap_cm=float(f['gap_hartree'])*219474.6313705+posterior*8065.54393734921)
        models[tag]=dict(origin_cm=model.origin_cm,wi=model.initial_frequencies_cm.tolist(),wf=model.final_frequencies_cm.tolist())
        for temp in (0,300):
            for step,points,grid in ((.25,4097,'base'),(.125,8193,'fine')):
                print(ENV,tag,temp,grid,flush=True)
                save(d/f'TD_{temp}K_{grid}',harmonic_vibronic_td(model,operator='FCHT',temperature_K=float(temp),time_step_fs=step,time_points=points,gaussian_sigma_cm=80.,workers=8))
        print(ENV,tag,'TI',flush=True)
        save(d/'TI_0K',harmonic_vibronic_ti(model,operator='FCHT',selection='adaptive',target_fraction=.9999,
            maximum_states=2000000,maximum_transitions=2000000,maximum_integrals=4000000,workers=8,line_format='columns',
            checkpoint_path=str(d/'TI_checkpoint.npz'),resume=(d/'TI_checkpoint.npz').exists()))
(DEST/'models.json').write_text(json.dumps(models,indent=2)+'\n')
# Pin every loaded MATRIX module, including the exact TRINITY/SATI implementation.
loaded={}
for name,module in list(sys.modules.items()):
    file=getattr(module,'__file__',None)
    if name.startswith('matrix_') and file and Path(file).is_file():loaded[file]=hashlib.sha256(Path(file).read_bytes()).hexdigest()
(DEST/'loaded_source_hashes.json').write_text(json.dumps(loaded,indent=2)+'\n')
print(ENV,'completed',flush=True)
