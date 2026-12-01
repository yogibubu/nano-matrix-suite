"""Track a common bound state and run existing SATI analytic VH-FCHT spectra."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import os,sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent/'pyrazine'
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
SATI=Path(os.environ['SATI_SOURCE'])
sys.path[:0]=[str(SATI/'packages'/p/'src') for p in ('matrix-trinity','matrix-gf')]
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
from matrix_gfn2.basis import contracted_overlap
from matrix_apoc.state import ExcitedState,transition_density_overlap
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState,harmonic_vibronic_from_esalc
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_workflow import vibronic_json_value

def read(env):
    a=dict(np.load(OUT/env/'electronic.npz'))
    basis=SimpleNamespace(**{k[6:]:v for k,v in a.items() if k.startswith('basis_')})
    orbitals=_cartesian_basis_functions(SimpleNamespace(coordinates_bohr=a['coordinates_bohr'],basis=basis))
    return a,orbitals,basis.spherical_to_cartesian

a,oa,ta=read('vacuum');b,ob,tb=read('water')
cross=ta.T@np.array([[contracted_overlap(i,j) for j in ob] for i in oa])@tb

def electronic(a,r):
    tdm=np.einsum('pi,i,qi->pq',a['C'][:,a['occ']],a['U'][:,r],a['C'][:,a['vir']])
    return ExcitedState(r+1,tdm,energy_hartree=float(a['energies'][r]))

ca=json.loads((OUT/'vacuum/curvatures.json').read_text());cb=json.loads((OUT/'water/curvatures.json').read_text())
rows=[]
for r in ca['roots']:
    scores=np.array([transition_density_overlap(electronic(a,r['root']-1),electronic(b,s),cross,
        overlap_reference=a['S'],overlap_candidate=b['S'])[0] for s in range(len(b['energies']))])
    order=np.argsort(scores)[::-1];best=int(order[0])+1
    target=next((s for s in cb['roots'] if s['root']==best),None)
    margin=float(scores[order[0]]-scores[order[1]])
    good=bool(r['root']==1 and best==1 and target and r['positive_curvature'] and target['positive_curvature'] and scores[order[0]]>=.9 and margin>=.1)
    rows.append(dict(vacuum_root=r['root'],water_root=best,overlap=float(scores[order[0]]),margin=margin,
        vacuum_positive_curvature=r['positive_curvature'],water_positive_curvature=None if target is None else target['positive_curvature'],accepted=good))
selection=dict(molecule='pyrazine',solvent='ALPB water',policy='predeclared S1 n-pi* root 1 in both media, positive complete VH curvatures, APOC overlap >=0.9 and margin >=0.1 over all roots; a fixed previous n-pi* endpoint shifts only the final spectrum',matches=rows)
chosen=next((r for r in rows if r['accepted']),None);selection['chosen']=chosen
(OUT/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
print('Selection',json.dumps(selection),flush=True)
assert chosen is not None,'No common bound VH state; do not generate an artificial spectrum'

def save(path,result):
    arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)}
    metadata={k:v for k,v in result.items() if k not in arrays}
    for key in ('line_columns','components','component_densities_au2_per_cm'):
        for k,v in metadata.pop(key,{}).items():arrays[key+'_'+k]=v
    np.savez_compressed(str(path)+'.npz',**arrays)
    Path(str(path)+'.json').write_text(json.dumps(vibronic_json_value(metadata),indent=2)+'\n')

for env in ('vacuum','water'):
    dest=OUT/env;root=chosen[env+'_root'];f=dict(np.load(dest/f'root_{root}.npz'));n=len(f['gradient'])
    ident=hashlib.sha256(f['Q'].tobytes()).hexdigest()
    initial=ESALCHarmonicState(f['F0'],np.eye(n),np.zeros(n),ident,label='GFN2 S0 '+env)
    final=ESALCHarmonicState(f['F1'],np.eye(n),np.zeros(n),ident,gradient_hartree=f['gradient'],label=f'native sTDA root {root}')
    model=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=float(f['gap_hartree'])*219474.6313705,
        transition_dipole_au=f['mu'],transition_gradient_esalc_au=f['dmu'],pes_model='VH')
    parameters=json.loads((OUT.parent/'previous_three_channel_parameters.json').read_text())['parameters']
    posterior=parameters['n_to_pi_star_ev']
    raw_origin=model.origin_cm
    model=replace(model,electronic_gap_cm=model.electronic_gap_cm+posterior*8065.54393734921,
        provenance={**model.provenance,'posterior_spectrum_offset_ev':posterior,'offset_source':'previous frozen n-pi* endpoint; not fit to this spectrum',
            'raw_origin_cm':raw_origin,'derivatives':'native uncorrected Hamiltonian; posterior offset has no derivatives'})
    assert model.origin_cm>0
    (dest/'calibration.json').write_text(json.dumps(dict(posterior_spectrum_offset_ev=posterior,raw_origin_cm=raw_origin,
        displayed_origin_cm=model.origin_cm,note='constant translation of the final spectrum; no corrected-force or corrected-Hessian claim'),indent=2)+'\n')
    np.savez_compressed(dest/'model.npz',wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,
        J=model.mode_map,shift=model.final_shift_dimensionless,mu=model.transition_dipole_au,
        dmu=model.transition_gradient_dimensionless_au,gap=model.electronic_gap_cm,origin=model.origin_cm)
    for temperature in (0.,300.):
        for step,points,tag in ((.25,4097,'base'),(.125,8193,'fine')):
            name=f'TD_{int(temperature)}K_{tag}';print('Starting',env,name,flush=True)
            save(dest/name,harmonic_vibronic_td(model,operator='FCHT',temperature_K=temperature,
                time_step_fs=step,time_points=points,gaussian_sigma_cm=80.,workers=8))
            print('Completed',env,name,flush=True)
    print('Starting TI',env,flush=True)
    save(dest/'TI_0K',harmonic_vibronic_ti(model,operator='FCHT',selection='adaptive',target_fraction=.999,
        maximum_states=1000000,maximum_transitions=1000000,maximum_integrals=4000000,workers=8,
        line_format='columns',checkpoint_path=str(dest/'TI_checkpoint.npz'),resume=(dest/'TI_checkpoint.npz').exists()))
    print('Completed TI',env,flush=True)
