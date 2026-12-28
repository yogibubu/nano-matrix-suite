"""Fixed-shape +/-1 cm^-1 barrier sensitivity on saved molecular fields."""
from dataclasses import replace
import json
from pathlib import Path
import socket

if socket.getfqdn() != "oracle.sns.it":
    raise SystemExit("Verified compute host required")
import numpy as np
from matrix_rovib.lam_rotation import read_lam_rotation_surface, solve_lam_basis, solve_lam_rotation

root=Path(__file__).resolve().parent
out=root/"output"
reference=json.loads((root/"reference/methyl/bath_and_barrier_shape/result_bath_six3.json").read_text())
baseline=json.loads((out/"comparison.json").read_text())
surface=read_lam_rotation_surface(out/"lock_fourier_sine_surface.npz")
phase=np.asarray(surface.coordinates[0])
coefficients=np.asarray(reference["profile"]["coefficients"])
shape=(1-np.cos(3*phase[:,None]*np.arange(1,len(coefficients)+1)))@coefficients
# Same wavenumber-to-frequency conversion used by the archived electronic profile.
import sys
sys.path.insert(0,str(root/"reference"))
import engine

def energy(result,parent,sector):
    found=[v for v in result.blocks[parent[0]].levels if (v.Ka,v.Kc)==parent[1:]
           and v.symmetry_sector==sector and v.torsional_state==0]
    if len(found)!=1:
        raise ValueError((parent,sector,len(found)))
    return found[0].energy_MHz

reports={}
for shift in (-1.,1.):
    label="minus1" if shift<0 else "plus1"
    target=out/f"barrier_{label}.json"
    if target.exists():
        reports[label]=json.loads(target.read_text())
        continue
    changed=replace(surface,potential_MHz=surface.potential_MHz+shift*engine.CM_MHZ*shape[:,None])
    print("Solving barrier shift",shift,"cm^-1",flush=True)
    basis=solve_lam_basis(changed,state_count=600,primitive_basis="fourier-sine")
    labels=np.asarray(basis.symmetry_sectors)
    if any(np.count_nonzero(labels==s)<192 for s in (0,1,2)):
        raise ValueError("The retained domain does not contain 192 states per sector")
    keep=np.sort(np.concatenate([np.flatnonzero(labels==s)[:192] for s in (0,1,2)]))
    basis=replace(basis,energies_MHz=basis.energies_MHz[keep],vectors=basis.vectors[:,keep],
        symmetry_sectors=tuple(labels[keep]),
        sector_state_indices=tuple(np.asarray(basis.sector_state_indices)[keep]),
        quadrature_momenta=tuple(a[:,keep] for a in basis.quadrature_momenta),
        quadrature_second_momenta=tuple(a[:,keep] for a in basis.quadrature_second_momenta))
    result=solve_lam_rotation(changed,j_values=range(5),lam_state_count=576,
        primitive_basis="fourier-sine",lam_basis=basis,level_count=27,assembly_backend="python")
    values=[]
    for upper,lower in (((3,1,3),(4,0,4)),((2,1,2),(3,0,3)),((1,1,1),(2,0,2))):
        frequencies=[abs(energy(result,upper,s)-energy(result,lower,s)) for s in (0,1)]
        values.append(abs(frequencies[1]-frequencies[0]))
    reports[label]=dict(barrier_shift_cm=shift,splittings_MHz=values,
        gap_MHz=energy(result,(0,0,0),1)-energy(result,(0,0,0),0))
    target.write_text(json.dumps(reports[label],indent=2)+"\n")
    print(json.dumps(reports[label]),flush=True)
    del result,basis
f0=np.array([r["splitting_MHz"] for r in baseline["lines"]])*1000
fp=np.array(reports["plus1"]["splittings_MHz"])*1000
fm=np.array(reports["minus1"]["splittings_MHz"])*1000
derivative=(fp-fm)/2
curvature=fp+fm-2*f0
diagnostics={}
# Table 1 fitted differences are derived from its printed obs-minus-calc columns.
for name,target in (("observed",np.array([472.,467.,504.])),
                    ("published_effective_fit",np.array([471.,476.,496.]))):
    residual=f0-target
    tangent_shift=-float(derivative@residual/(derivative@derivative))
    remainder=residual+tangent_shift*derivative
    diagnostics[name]=dict(residuals_kHz=residual.tolist(),
        tangent_barrier_shift_cm=tangent_shift,
        tangent_residuals_kHz=remainder.tolist(),
        tangent_RMS_kHz=float(np.sqrt(np.mean(remainder**2))),
        fraction_squared_error_along_barrier_direction=float(
            1-(remainder@remainder)/(residual@residual)))
report=dict(
    purpose="Fixed-shape barrier sensitivity; the original prediction is retained",
    reference_barrier_cm=reference["profile"]["electronic_barrier_cm1"],
    perturbations=reports,
    derivative_kHz_per_cm=derivative.tolist(),second_difference_kHz=curvature.tolist(),
    linear_diagnostics=diagnostics,quantum_chemistry_jobs=0)
(out/"barrier_sensitivity.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2),flush=True)
