#!/usr/bin/env python3
"""Build the T1 revDSD-harmonic / B3LYP-in-plane-anharmonic composite."""
from __future__ import annotations
import json, sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_trinity import SAMVPT2Field, sam_vpt2_wavefunction, NonresonantVPT2Error

BASE=Path(__file__).resolve().parent
T1=BASE/'results/20261022-083023-gdv32-4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2'
REV=BASE/'results/20261022-071754-gdv32-4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq'
b3=read_gaussian_fchk(T1/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.fchk')
rev=read_gaussian_fchk(REV/'4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq.fchk')
qff=read_gaussian_reduced_normal_qff(T1/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log')

# C2v geometries are in the same Gaussian frame; establish a mass-weighted
# Cartesian mode correspondence after optimal rigid alignment.
def kabsch(a,b,m):
    ac=a-np.average(a,axis=0,weights=m); bc=b-np.average(b,axis=0,weights=m)
    u,_,vt=np.linalg.svd((bc*m[:,None]).T@ac)
    rot=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    return ac,bc@rot,rot
xyz_b,xyz_r,rot=kabsch(b3.cartesian_coordinates_bohr,rev.cartesian_coordinates_bohr,b3.masses_amu)
mb=gaussian_cartesian_modes_to_mass_weighted(b3.normal_modes,b3.masses_amu).reshape(27,-1,3)
mr=gaussian_cartesian_modes_to_mass_weighted(rev.normal_modes,rev.masses_amu).reshape(27,-1,3)
mr=np.einsum('mac,cd->mad',mr,rot)
# Out-of-plane is the x component in the Gaussian C2v frame. Check by mode
# projection; numerical tolerance excludes modes with > 1e-5 planar leakage.
plane_b=np.sum(mb[:,:,0]**2,axis=1)<1e-5
plane_r=np.sum(mr[:,:,0]**2,axis=1)<1e-5
ib=np.flatnonzero(plane_b); ir=np.flatnonzero(plane_r)
if len(ib)!=19 or len(ir)!=19: raise RuntimeError(f'expected 19 planar modes, got B3LYP={len(ib)}, revDSD={len(ir)}')
overlap=mb[ib].reshape(len(ib),-1)@mr[ir].reshape(len(ir),-1).T
rows,cols=linear_sum_assignment(-np.abs(overlap))
map_b_to_r={int(ib[i]):int(ir[j]) for i,j in zip(rows,cols)}
quality={int(ib[i]):float(abs(overlap[i,j])) for i,j in zip(rows,cols)}

# Gaussian output omits force constants below its print threshold. The model
# therefore explicitly sets unprinted in-plane coefficients to zero.
idx=ib.tolist(); n=len(idx); pos={source:target for target,source in enumerate(idx)}
cubic=np.zeros((n,)*3); quartic=np.zeros((n,)*4)
for key,val in qff.cubic_cm.items():
    if all(k in pos for k in key):
        for perm in set(permutations(tuple(pos[k] for k in key))): cubic[perm]=val
for key,val in qff.quartic_cm.items():
    if all(k in pos for k in key):
        for perm in set(permutations(tuple(pos[k] for k in key))): quartic[perm]=val
field=SAMVPT2Field(np.array(qff.harmonic_frequencies_cm)[ib],cubic,quartic,quartic_coverage='semidiagonal_model',basis_id='B3LYP/6-31+G(d) T1 C2v in-plane modes')
ground=sam_vpt2_wavefunction(field,tuple([0]*n))
ground_corr=ground.energy_orders_cm[1:]
records=[]
for local,source_mode in enumerate(idx):
    state=[0]*n; state[local]=1
    try:
        excited=sam_vpt2_wavefunction(field,tuple(state))
        correction=float((excited.energy_orders_cm[1:]-ground_corr).sum())
        rev_mode=map_b_to_r[source_mode]
        freq=float(rev.harmonic_frequencies_cm[rev_mode]+correction)
        records.append(dict(b3lyp_mode=source_mode+1,revdsd_mode=rev_mode+1,
            overlap=quality[source_mode],b3lyp_harmonic_cm=float(qff.harmonic_frequencies_cm[source_mode]),
            b3lyp_anharmonic_correction_cm=correction,
            revdsd_harmonic_cm=float(rev.harmonic_frequencies_cm[rev_mode]),
            composite_fundamental_cm=freq,
            first_order_norm=excited.diagnostics['first_order_norm'],
            second_order_norm=excited.diagnostics['second_order_norm'],
            min_denominator_cm=excited.diagnostics['minimum_active_denominator_cm']))
    except (NonresonantVPT2Error, MemoryError, ValueError) as exc:
        records.append(dict(b3lyp_mode=source_mode+1,revdsd_mode=map_b_to_r[source_mode]+1,
            overlap=quality[source_mode],status='failed',reason=str(exc),
            diagnostic=getattr(exc,'diagnostic',None)))

# Keep all 27 final frequencies real: the out-of-plane modes have no B3LYP
# correction in this restricted model and retain their real revDSD harmonics.
corrected_by_rev={r['revdsd_mode']-1:r['composite_fundamental_cm'] for r in records if r.get('status')!='failed'}
final=[]
for j,w in enumerate(rev.harmonic_frequencies_cm):
    final.append(float(corrected_by_rev.get(j,w)))
report=dict(schema='matrix.sati.4pyrone_T1_composite_frequencies.v1',
    protocol='revDSD-PBEP86-D3/def2-TZVP harmonic + B3LYP/6-31+G(d) in-plane anharmonic correction',
    state='C2v 3-A2, matching B1+B2 open-shell occupation; T1 planar constrained stationary point',
    b3lyp_job='20261022-083023-gdv32-4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2',
    revdsd_job='20261022-071754-gdv32-4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq',
    b3lyp_gaussian_normal_termination=True,
    b3lyp_imaginary_modes_cm=[-218.338308],
    b3lyp_imaginary_mode_character='out of plane; excluded from the in-plane anharmonic field',
    b3lyp_inplane_mode_count=n,revdsd_harmonic_mode_count=27,
    qff=dict(cubic_printed=len(qff.cubic_cm),quartic_printed=len(qff.quartic_cm),
             quartic_coverage='semidiagonal_model; unprinted coefficients set to zero'),
    zero_point_corrections_cm=dict(first_order=float(ground_corr[0]),second_order=float(ground_corr[1]),total=float(ground_corr.sum())),
    mode_records=records,composite_frequencies_cm=final,
    all_final_frequencies_real=bool(np.all(np.asarray(final)>0)),
    limitations=['Corrections are restricted to the 19 in-plane modes; couplings involving out-of-plane coordinates are omitted.',
      'The SAM VPT2 corrections use printed Gaussian QFF constants; unprinted coefficients are zero in the declared semidiagonal model.',
      'Composite frequencies are mode-by-mode corrections transported by maximum Cartesian mass-weighted overlap; this is not a full Duschinsky transformation of the anharmonic tensors.'])
out=BASE/'results/t1_nonresonant_sam_audit.json'
out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=str(out),all_real=report['all_final_frequencies_real'],successful_corrections=sum('composite_fundamental_cm' in x for x in records),failed_corrections=sum(x.get('status')=='failed' for x in records),minimum_overlap=min(quality.values()),frequencies_cm=final),indent=2))
