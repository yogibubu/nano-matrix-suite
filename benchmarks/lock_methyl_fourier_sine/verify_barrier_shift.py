"""Direct finite-shift barrier check against the archived linear response."""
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

shift = -3.16
reports={}
for shift in (shift,):
    label="minus3p16"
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

observed = np.array([472., 467., 504.])
direct = np.array(reports["minus3p16"]["splittings_MHz"]) * 1000
original = np.array([r["splitting_MHz"] for r in baseline["lines"]]) * 1000
sensitivity = json.loads((out/"barrier_sensitivity.json").read_text())
derivative = np.array(sensitivity["derivative_kHz_per_cm"])
linear = original + shift * derivative
residual = direct - observed
linear_residual = linear - observed
report = dict(
    purpose="Direct fixed-shape barrier verification at the specified -3.16 cm^-1 shift",
    reference_barrier_cm=reference["profile"]["electronic_barrier_cm1"],
    verified_barrier_cm=reference["profile"]["electronic_barrier_cm1"]+shift,
    barrier_shift_cm=shift,
    identity=baseline["identity"],
    direct_splittings_kHz=direct.tolist(),
    original_splittings_kHz=original.tolist(),
    observed_splittings_kHz=observed.tolist(),
    linear_splittings_kHz=linear.tolist(),
    direct_residuals_kHz=residual.tolist(),
    direct_minus_linear_kHz=(direct-linear).tolist(),
    RMS_kHz=float(np.sqrt(np.mean(residual**2))),
    original_RMS_kHz=baseline["RMS_kHz"],
    linear_RMS_kHz=float(np.sqrt(np.mean(linear_residual**2))),
    ground_A_E_gap_MHz=reports["minus3p16"]["gap_MHz"],
    quantum_chemistry_jobs=0,
    model_role="Sensitivity calculation using an experimentally motivated shift; original prediction retained",
)
(out/"barrier_direct_verification.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2),flush=True)
