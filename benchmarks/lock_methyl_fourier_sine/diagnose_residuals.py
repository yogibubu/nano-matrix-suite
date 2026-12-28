"""Reuse the fixed internal checkpoint to diagnose rotational-field errors."""
from dataclasses import replace
import json
from pathlib import Path
import socket

if socket.getfqdn() != "oracle.sns.it":
    raise SystemExit("Verified compute host required")
import numpy as np
from matrix_rovib.lam_rotation import (
    LAMBasis, LAMRotationWorkspace, read_lam_rotation_surface,
    solve_lam_rotation, _contracted_lam_operators, _lam_contraction_digest,
)

root=Path(__file__).resolve().parent
out=root/"output"
cache=out/"basis"
m=json.loads((cache/"metadata.json").read_text())
b=LAMBasis(np.load(cache/"energies.npy"),np.load(cache/"vectors.npy"),(),None,
    m["diagonalizer_backend"],tuple(m["symmetry_sectors"]),tuple(m["sector_state_indices"]),
    primitive_representation="fourier-sine",primitive_size=2925,diagnostics=m["diagnostics"],
    quadrature_momenta=tuple(np.load(cache/f"p{i}.npy") for i in range(2)),
    quadrature_second_momenta=tuple(np.load(cache/f"p2_{i}.npy") for i in range(2)))
s=read_lam_rotation_surface(out/"lock_fourier_sine_surface.npz")
contracted=_contracted_lam_operators(s,b)

def run(surface,operators):
    workspace=LAMRotationWorkspace(b,operators,None,_lam_contraction_digest(surface),None,
                                  576,True,primitive_basis="fourier-sine")
    return solve_lam_rotation(surface,j_values=range(5),lam_state_count=576,
                             primitive_basis="fourier-sine",workspace=workspace,
                             level_count=27,assembly_backend="python")

def level(result,parent,sector=0):
    found=[v for v in result.blocks[parent[0]].levels if (v.Ka,v.Kc)==parent[1:]
           and v.symmetry_sector==sector and v.torsional_state==0]
    if len(found)!=1:
        raise ValueError((parent,sector,len(found)))
    return found[0].energy_MHz

def summarize(result):
    e0=level(result,(0,0,0))
    e01=level(result,(1,0,1))-e0
    e11=level(result,(1,1,1))-e0
    e10=level(result,(1,1,0))-e0
    abc=[(e11+e10-e01)/2,(e01+e10-e11)/2,(e01+e11-e10)/2]
    lines=[]
    for upper,lower in (((3,1,3),(4,0,4)),((2,1,2),(3,0,3)),((1,1,1),(2,0,2))):
        f=[abs(level(result,upper,k)-level(result,lower,k)) for k in (0,1)]
        lines.append(abs(f[1]-f[0]))
    residuals=1000*(np.array(lines)-np.array([.472,.467,.504]))
    return dict(effective_ABC_MHz=abc,splittings_MHz=lines,residuals_kHz=residuals.tolist(),
                RMS_kHz=float(np.sqrt(np.mean(residuals**2))))
baseline=run(s,contracted)
original=summarize(baseline)
target=np.array([28475.3075,2296.4338,2187.5328])
delta=target-np.array(original["effective_ABC_MHz"])
reports={"original":original}
for label,indices in (("A_only",[0]),("B_C_only",[1,2]),("A_B_C",[0,1,2])):
    correction=np.zeros(3)
    correction[indices]=delta[indices]
    r=np.asarray(s.R_MHz).copy()
    changed={key:value.copy() for key,value in contracted.items()}
    for a in range(3):
        r[...,a,a]+=correction[a]
        changed["quadratic"][a,a]+=correction[a]*np.eye(len(b.energies_MHz))
    surface=replace(s,R_MHz=r)
    report=summarize(run(surface,changed))
    report["constant_R_correction_MHz"]=correction.tolist()
    reports[label]=report
    print(label,json.dumps(report),flush=True)
result=dict(
    purpose="External rotational calibration diagnostic; original molecular prediction retained",
    source="Kolesnikova et al. 2018 Table 1 rotational constants",
    note="Only constant diagonal R shifts are applied; V,F,rho,geometric scalar and the internal basis are fixed",
    target_ABC_MHz=target.tolist(),cases=reports)
(out/"rotational_residual_diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")
