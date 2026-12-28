"""Compare all-sector and sectorwise contractions on the saved methyl basis.

Uses an archived frozen molecular dipole. No electronic acquisition, internal
basis reconstruction, or fitted dipole surface is introduced.
"""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
from time import perf_counter

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('saved',type=Path)
parser.add_argument('reference',type=Path)
parser.add_argument('out',type=Path)
a=parser.parse_args()
if socket.getfqdn().lower() not in {'oracle.sns.it','mac-2.homenet.telecomitalia.it'}:
    raise SystemExit('Use a verified compute host')
import numpy as np
import matrix_rovib.lam_rotation as rotation
from matrix_rovib.lam_fourier_sine import contract_fourier_sine_lam_operators
from matrix_gaussian.fchk import _read_fchk_blocks

spec=importlib.util.spec_from_file_location('matrix_rovib._reference_contract',Path(__file__).with_name('reference_contract.py'))
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
a.out.mkdir(parents=True,exist_ok=True)
surface=rotation.read_lam_rotation_surface(a.saved/'lock_fourier_sine_surface.npz')
cache=a.saved/'basis'; meta=json.loads((cache/'metadata.json').read_text())
basis=rotation.LAMBasis(np.load(cache/'energies.npy'),np.load(cache/'vectors.npy',mmap_mode='r'),(),None,
    meta['diagonalizer_backend'],tuple(meta['symmetry_sectors']),tuple(meta['sector_state_indices']),
    primitive_representation='fourier-sine',primitive_size=2925,diagnostics=meta['diagnostics'],
    quadrature_momenta=tuple(np.load(cache/f'p{i}.npy',mmap_mode='r') for i in range(2)),
    quadrature_second_momenta=tuple(np.load(cache/f'p2_{i}.npy',mmap_mode='r') for i in range(2)))
# Rotate the archived molecular dipole into the same fixed frame as the field.
sys.path.insert(0,str(a.reference))
import engine
cfg=json.loads((a.reference/'methyl/corner_cutting/full_methyl.json').read_text())
fchk_path=a.reference/'methyl/bath_and_barrier_shape/axis012.fchk'
point=_read_fchk_blocks(fchk_path)
target=engine.evaluate(np.array([np.deg2rad(12.)]),np.asarray(cfg['plots']['geometry_fourier'])).reshape(-1,3)
aligned,frame=engine.align(np.asarray(point['Current cartesian coordinates']).reshape(-1,3)*.529177210903,target,
                           np.asarray(cfg['masses']),np.arange(len(target)))
mu=np.asarray(point['Dipole Moment'])@frame
surface=replace(surface,dipole_au=np.broadcast_to(mu,surface.grid_shape+(3,)))
identity=dict(host=socket.getfqdn(),source_fchk_sha256=hashlib.sha256(fchk_path.read_bytes()).hexdigest(),
              dipole_model='constant archived molecular dipole in the fixed field frame',
              dipole_au=mu.tolist(),frame_rotation=frame.tolist(),
              frame_alignment_RMS_A=float(np.sqrt(np.mean((aligned-target)**2))),
              saved_basis=str(a.saved),retained_states=len(basis.energies_MHz),electronic_jobs=0,
              requested_BLAS_threads=16,temperature_K=20.)
report=dict(identity=identity,runs={})
outputs={}; contractions={}; dipoles={}; results={}
original_dipole=rotation._contract_lam_dipole_values
for name,contract in [('full',reference.contract_fourier_sine_lam_operators),
                      ('sectors',contract_fourier_sine_lam_operators)]:
    times=[]
    for repeat in range(3):
        start=perf_counter(); values=contract(surface,basis);times.append(perf_counter()-start)
    contractions[name]=values
    workspace=rotation.LAMRotationWorkspace(basis,values,None,rotation._lam_contraction_digest(surface),
              None,len(basis.energies_MHz),True,'fourier-sine',None,None)
    start=perf_counter()
    result=rotation.solve_lam_rotation(surface,j_values=range(5),lam_state_count=len(basis.energies_MHz),
              workspace=workspace,primitive_basis='fourier-sine',level_count=27,
              reuse_conjugate_sectors=False,assembly_backend='python')
    solve_seconds=perf_counter()-start
    results[name]=result
    seen=[]; projection_times=[]
    def project(basis,primitive,*,preserve_sectors=False):
        start=perf_counter()
        value=(original_dipole(basis,primitive,preserve_sectors=preserve_sectors)
               if name=='sectors' else tuple(basis.vectors.conj().T @
               (primitive[:, axis, None]*basis.vectors) for axis in range(3)))
        projection_times.append(perf_counter()-start);seen.extend(value)
        return value
    rotation._contract_lam_dipole_values=project
    try:
        start=perf_counter()
        rows=rotation.lam_rotation_transitions(surface,result,temperature_K=20.,include_level_indices=True)
        transitions_seconds=perf_counter()-start
    finally:
        rotation._contract_lam_dipole_values=original_dipole
    dipoles[name]=seen;outputs[name]=rows
    report['runs'][name]=dict(contraction_repeat_seconds=times,contraction_median_seconds=float(np.median(times)),
       solve_seconds=solve_seconds,dipole_projection_seconds=sum(projection_times),
       transitions_seconds=transitions_seconds,transitions=len(rows),
       total_line_strength=sum(r['Line strength'] for r in rows),total_intensity=sum(r['Intensity'] for r in rows))
    (a.out/f'{name}_transitions.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(name,report['runs'][name],flush=True)
report['operator_maximum_error_MHz']={key:float(np.max(abs(contractions['full'][key]-contractions['sectors'][key]),initial=0.)) for key in contractions['full']}
report['dipole_maximum_error_au']=max(float(np.max(abs(x-y))) for x,y in zip(dipoles['full'],dipoles['sectors'],strict=True))
report['level_maximum_error_Hz']=max(float(np.max(abs(x.energies_MHz-results['sectors'].blocks[J].energies_MHz)))*1e6 for J,x in results['full'].blocks.items())
fields=('Jl','Ka_l','Kc_l','vt_l','Ju','Ka_u','Kc_u','vt_u')
def grouped(rows,merge_E=False):
    groups={}
    for row in rows:
        low=row['symmetry_sector_l'];up=row['symmetry_sector_u']
        if merge_E:
            low=0 if low==0 else 1; up=0 if up==0 else 1
        key=tuple(row[k] for k in fields)+(low,up)
        groups.setdefault(key,[]).append(row)
    return groups
maximum_strength=max(r['Line strength'] for r in outputs['full'])
for merge_E in (False,True):
    full=grouped(outputs['full'],merge_E); sectors=grouped(outputs['sectors'],merge_E)
    missing=full.keys() ^ sectors.keys()
    missing_strength=sum(r['Line strength'] for k in missing for r in full.get(k,sectors.get(k,[])))
    strength_error=0.;intensity_error=0.;frequency_error=0.;relative_bright=0.
    for key in full.keys() & sectors.keys():
        left,right=full[key],sectors[key]
        l=sum(r['Line strength'] for r in left); r=sum(r['Line strength'] for r in right)
        strength_error=max(strength_error,abs(l-r))
        intensity_error=max(intensity_error,abs(sum(v['Intensity'] for v in left)-sum(v['Intensity'] for v in right)))
        if l>maximum_strength*1e-12: relative_bright=max(relative_bright,abs(l-r)/l)
        if len(left)==len(right):
            frequency_error=max(frequency_error,max(abs(x['Frequency (MHz)']-y['Frequency (MHz)'])*1e6
                 for x,y in zip(sorted(left,key=lambda v:v['Frequency (MHz)']),sorted(right,key=lambda v:v['Frequency (MHz)']),strict=True)))
    report['E_summed' if merge_E else 'resolved']=dict(groups_full=len(full),groups_sectors=len(sectors),
       unmatched_groups=len(missing),unmatched_strength=missing_strength,
       max_strength_absolute_error=strength_error,max_intensity_absolute_error=intensity_error,
       max_relative_strength_error_above_1e_minus12_peak=relative_bright,max_frequency_error_Hz=frequency_error)
# Compare complete quasi-degenerate projector spans without replacing any
# physical eigenvector by a transported mixture. Ten Hz resolves the stable
# rotational spectrum while grouping its numerically fragile ~1 Hz pair.
from matrix_rovib.subspace_transport import transport_spectral_subspaces
state_groups={'full':{},'sectors':{}}; spans={}; minimum_overlap=1.
for J,left in results['full'].blocks.items():
    right=results['sectors'].blocks[J]
    audit=transport_spectral_subspaces(left.energies_MHz,right.energies_MHz,
        left.vectors.conj().T@right.vectors,gap_tolerance=1e-5)
    minimum_overlap=min(minimum_overlap,audit['minimum_principal_overlap'])
    spans[J]=audit['subspaces']
    for group,span in enumerate(audit['subspaces']):
        for name,block,indices in [('full',left,span['reference_indices']),
                                   ('sectors',right,span['current_indices'])]:
            for index in indices:
                level=block.levels[index]
                key=(J,level.Ka,level.Kc,level.torsional_state,level.sector_index,level.symmetry_sector)
                if key in state_groups[name]: raise ValueError('Ambiguous state label')
                state_groups[name][key]=group

def span_groups(name):
    out={}; internal=[]
    for row in outputs[name]:
        keys=[]
        for side,Jkey in [('l','Jl'),('u','Ju')]:
            state=(row[Jkey],row['Ka_'+side],row['Kc_'+side],row['vt_'+side],
                   row['alpha_'+side],row['symmetry_sector_'+side])
            keys.append((row[Jkey],state_groups[name][state]))
        if keys[0]==keys[1]: internal.append(row);continue
        out.setdefault(tuple(keys),[]).append(row)
    return out,internal
left,internal_left=span_groups('full');right,internal_right=span_groups('sectors')
if left.keys()!=right.keys(): raise ValueError('Unmatched resolved projector transitions')
span_error=max(abs(sum(r['Line strength'] for r in left[k])-sum(r['Line strength'] for r in right[k])) for k in left)
intensity_error=max(abs(sum(r['Intensity'] for r in left[k])-sum(r['Intensity'] for r in right[k])) for k in left)
self_errors=[]
for J,groups in spans.items():
    for span in groups:
        if len(span['reference_indices'])<=1: continue
        strengths=[]
        for name,indices in [('full',span['reference_indices']),('sectors',span['current_indices'])]:
            vectors=results[name].blocks[J].vectors[:,indices].reshape(len(basis.energies_MHz),2*J+1,len(indices))
            amplitude=np.zeros((len(indices),len(indices)),complex)
            for axis,label in enumerate(('a','b','c')):
                rot=rotation.dipole_transition_matrix(J,J,label,results[name].representation)
                amplitude+=np.einsum('air,ab,bjs,ij->rs',vectors.conj(),dipoles[name][axis],vectors,rot,optimize=True)
            strengths.append(float(np.sum(abs(amplitude)**2)))
        self_errors.append(abs(strengths[0]-strengths[1]))
report['projector_strengths']=dict(gap_tolerance_Hz=10.,minimum_principal_overlap=minimum_overlap,
    resolved_groups=len(left),max_resolved_strength_error=span_error,
    max_resolved_intensity_error=intensity_error,max_self_block_strength_error=max(self_errors,default=0.),
    internal_line_count=len(internal_left),internal_intensity_full=sum(r['Intensity'] for r in internal_left),
    internal_intensity_sectors=sum(r['Intensity'] for r in internal_right),
    self_block_includes_zero_frequency_diagonal=True)
# Isolate operator contraction from the arbitrary eigenvector choice in a
# quasi-degenerate span by also comparing dipoles in the same eigenbasis.
fixed=rotation.lam_rotation_transitions(surface,results['full'],temperature_K=20.,include_level_indices=True)
reference_rows=outputs['full']
if len(fixed)!=len(reference_rows): raise ValueError('Fixed-basis transition count differs')
fixed_strength=max(abs(x['Line strength']-y['Line strength']) for x,y in zip(fixed,reference_rows,strict=True))
fixed_intensity=max(abs(x['Intensity']-y['Intensity']) for x,y in zip(fixed,reference_rows,strict=True))
report['fixed_eigenvectors']=dict(transitions=len(fixed),max_strength_absolute_error=fixed_strength,
    max_intensity_absolute_error=fixed_intensity,
    max_strength_error_relative_to_peak=fixed_strength/maximum_strength)
report['acceptance']=dict(frequency_Hz=1.,dipole_au=1e-10,fixed_basis_strength_fraction_of_peak=1e-10,
    intensity_comparison='fixed eigenvectors for contraction; complete projector spans for independent diagonalizations')
report['passed']=bool(report['level_maximum_error_Hz']<1 and report['resolved']['max_frequency_error_Hz']<1
    and report['dipole_maximum_error_au']<1e-10 and fixed_strength<1e-10*maximum_strength)
report['raw_eigenvector_lines']=report.pop('resolved')
report['C3_E_summed_lines']=report.pop('E_summed')
from check import verify
report['verification']=verify(report)
report['passed']=all(report['verification'].values())
(a.out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('identity','runs')},indent=2),flush=True)
