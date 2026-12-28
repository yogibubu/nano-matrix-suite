"""Replay saved methoxyacetaldehyde fields through the general LOCK path.

Run on a declared compute host. Existing reference scripts are used only
to evaluate their archived analytic field and load their fixed metric.
The nuclear and rotation diagonalizations use the general LOCK owners.
"""
from dataclasses import replace
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("outdir", type=Path)
args = parser.parse_args()
if socket.getfqdn().casefold() not in {"oracle.sns.it", "mac-2.homenet.telecomitalia.it"}:
    raise SystemExit("Run only on an authorized compute host")
root, out = args.reference.resolve(), args.outdir.resolve()
out.mkdir(parents=True, exist_ok=True)

import numpy as np
from matrix_rovib.lam_fourier_sine import fourier_sine_lam_surface
from matrix_rovib.lam_rotation import (
    LAMBasis, solve_lam_basis, solve_lam_rotation, write_lam_rotation_surface,
    read_lam_rotation_surface,
)

model = root/"methyl/bath_and_barrier_shape"
reference = json.loads((model/"result_bath_six3.json").read_text())
reference_blend = json.loads((model/"e_blend_fixed_model.json").read_text())
run_identity = dict(
    host=socket.getfqdn(),
    reference_sha256=hashlib.sha256((model/"result_bath_six3.json").read_bytes()).hexdigest(),
    metric_sha256=hashlib.sha256((root/"methyl/relaxed_skeletal_qx/skeletal_metric_120_56_2.5.npz").read_bytes()).hexdigest(),
    basis_counts=[117, 25], quadrature_counts=[360, 56],
    retained_states_per_sector=192, J_values=list(range(5)),
    quantum_chemistry_jobs=0,
)
print(json.dumps(run_identity), flush=True)
identity_file = out/"identity.json"
if identity_file.exists() and json.loads(identity_file.read_text()) != run_identity:
    raise ValueError("Existing checkpoint belongs to another field or request")
identity_file.write_text(json.dumps(run_identity, indent=2)+"\n")
source_surface = out/"reference_fields.npz"
native_surface = out/"lock_fourier_sine_surface.npz"
timings = {}
if not source_surface.exists():
    coupled = root/"methyl/coupled_qx"
    transverse = root/"methyl/transverse_zpe"
    corner = root/"methyl/corner_cutting"
    skeletal = root/"methyl/relaxed_skeletal_qx"
    for directory in (root, coupled, transverse, corner, skeletal, model):
        sys.path.insert(0, str(directory))
    work = out/"field_evaluation"
    work.mkdir(exist_ok=True)
    for source in (corner/"full_methyl.json", *(transverse/f"q{q:03d}.fchk" for q in (0,24,36,60)),
                   model/"bath_nodes.json", model/"axis012.fchk", model/"axis048.fchk"):
        target=work/source.name
        if not target.exists():
            target.symlink_to(source)
    os.chdir(work)
    import bath
    bath.STORAGE=work
    bath.sk.STORAGE=skeletal

    class FieldsSaved(Exception):
        pass

    def save_fields(q,x,wx,S,F,rho,R,V,L,N,box,**kwargs):
        if (L,N,len(q),len(x),box) != (19,25,120,56,2.5):
            raise ValueError("Reference quadrature or primitive space changed")
        np.savez(source_surface,q=q,x=x,wx=wx,S=S,F=F,rho=rho,R=R,V=V)
        raise FieldsSaved
    bath.solver.solve_product=save_fields
    arguments=[]
    for name,value in dict(reference["settings"],tag="general_lock_fields").items():
        option="--"+name.replace("_","-")
        if value is True:
            arguments.append(option)
        elif isinstance(value,list):
            arguments.extend([option,*map(str,value)])
        elif value is not False and value is not None:
            arguments.extend([option,str(value)])
    sys.argv=["archived-field-evaluation",*arguments]
    try:
        bath.main()
    except FieldsSaved:
        pass
    os.chdir(out)
with np.load(source_surface) as data:
    q,x,wx=(data[k] for k in ("q","x","wx"))
    fields={name:np.concatenate([data[key]]*3,axis=0).reshape((-1,)+data[key].shape[2:])
            for name,key in (("potential_MHz","V"),("F_MHz","F"),("rho","rho"),("R_MHz","R"))}
surface=fourier_sine_lam_surface(
    bounds=((0.,2*np.pi),(-2.5,2.5)),basis_counts=(117,25),
    quadrature_counts=(360,56),periodic=(True,False),symmetry_orders=(3,1),
    fields=fields, labels=("methyl phase","skeletal displacement"),
    metadata={"model":"same archived hybrid methyl-skeletal field",
              "potential_contains":["electronic","spectator ZPE","geometric scalar"]})
np.testing.assert_allclose(surface.coordinates[0][:120],q,rtol=0,atol=2e-15)
np.testing.assert_allclose(surface.coordinates[1],x,rtol=0,atol=2e-15)
write_lam_rotation_surface(native_surface,surface)

cache=out/"basis"
if (cache/"metadata.json").exists():
    meta=json.loads((cache/"metadata.json").read_text())
    basis=LAMBasis(
        np.load(cache/"energies.npy"),np.load(cache/"vectors.npy"),(),None,
        meta["diagonalizer_backend"],tuple(meta["symmetry_sectors"]),tuple(meta["sector_state_indices"]),
        primitive_representation="fourier-sine",primitive_size=2925,diagnostics=meta["diagnostics"],
        quadrature_momenta=tuple(np.load(cache/f"p{i}.npy") for i in range(2)),
        quadrature_second_momenta=tuple(np.load(cache/f"p2_{i}.npy") for i in range(2)))
    timings.update(meta["timings"])
    print("Resumed saved general LOCK basis",flush=True)
else:
    print("Starting general Fourier-sine internal solve",flush=True)
    start=perf_counter()
    basis=solve_lam_basis(surface,state_count=600,primitive_basis="fourier-sine")
    labels=np.asarray(basis.symmetry_sectors)
    counts={int(s):int(np.count_nonzero(labels==s)) for s in np.unique(labels)}
    print("States before matching contraction",counts,flush=True)
    chosen=np.sort(np.concatenate([np.flatnonzero(labels==s)[:192] for s in (0,1,2)]))
    if any(counts.get(s,0)<192 for s in (0,1,2)):
        raise ValueError("Requested general basis does not cover 192 states in every sector")
    basis=replace(basis,
        energies_MHz=basis.energies_MHz[chosen],vectors=basis.vectors[:,chosen],
        symmetry_sectors=tuple(labels[chosen]),sector_state_indices=tuple(np.asarray(basis.sector_state_indices)[chosen]),
        quadrature_momenta=tuple(a[:,chosen] for a in basis.quadrature_momenta),
        quadrature_second_momenta=tuple(a[:,chosen] for a in basis.quadrature_second_momenta))
    timings["internal_solve_seconds"]=perf_counter()-start
    cache.mkdir(exist_ok=True)
    np.save(cache/"energies.npy",basis.energies_MHz)
    np.save(cache/"vectors.npy",basis.vectors)
    for i in range(2):
        np.save(cache/f"p{i}.npy",basis.quadrature_momenta[i])
        np.save(cache/f"p2_{i}.npy",basis.quadrature_second_momenta[i])
    meta=dict(diagonalizer_backend=basis.diagonalizer_backend,
        symmetry_sectors=list(map(int,basis.symmetry_sectors)),
        sector_state_indices=list(map(int,basis.sector_state_indices)),
        diagnostics=basis.diagnostics,timings=timings)
    (cache/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print("Starting general LOCK rotation",timings,flush=True)
start=perf_counter()
result=solve_lam_rotation(surface,j_values=range(5),lam_state_count=576,lam_basis=basis,
                         primitive_basis="fourier-sine",level_count=27,
                         reuse_conjugate_sectors=False,assembly_backend="python")
timings["rotation_seconds"]=perf_counter()-start

def level(parent,sector):
    found=[v for v in result.blocks[parent[0]].levels
           if (v.Ka,v.Kc)==parent[1:] and v.symmetry_sector==sector and v.torsional_state==0]
    if len(found)!=1:
        raise ValueError(f"Ambiguous parent {parent}, sector {sector}: {len(found)}")
    return found[0]

transitions=[((3,1,3),(4,0,4)),((2,1,2),(3,0,3)),((1,1,1),(2,0,2))]
lines=[]
for (upper,lower),original in zip(transitions,reference["solution"]["chi192"]["lines"],strict=True):
    row=dict(upper=upper,lower=lower)
    for sector,name in ((0,"nu_A_MHz"),(1,"nu_E_MHz"),(2,"nu_Eminus_MHz")):
        row[name]=abs(level(upper,sector).energy_MHz-level(lower,sector).energy_MHz)
    row["splitting_MHz"]=abs(row["nu_A_MHz"]-row["nu_E_MHz"])
    row["reference"]=original
    row["differences_Hz"]={key:1e6*(row[key]-original[key]) for key in ("nu_A_MHz","nu_E_MHz","splitting_MHz")}
    row["parent_purity"]=min(level(t,s).parent_purity for t in (upper,lower) for s in (0,1,2))
    lines.append(row)
gap=level((0,0,0),1).energy_MHz-level((0,0,0),0).energy_MHz
e_lines=[]
for upper,lower in (((3,2,2),(2,2,1)),((3,2,1),(2,2,0))):
    e_lines.append(level(upper,1).energy_MHz-level(lower,1).energy_MHz)
blend=1000*(e_lines[1]-e_lines[0])
blend_ref=reference_blend["comparisons"]["chi192"]["E_pair_signed_gap_kHz"]
rms=1000*np.sqrt(np.mean([(r["splitting_MHz"]-v)**2 for r,v in zip(lines,(.472,.467,.504))]))
maximum=max(abs(v) for row in lines for v in row["differences_Hz"].values())
gap_delta=1e6*(gap-reference["solution"]["gap_MHz"])
report=dict(identity=run_identity,timings=timings,lines=lines,gap_MHz=gap,gap_difference_Hz=gap_delta,
    blended_E_E_signed_kHz=blend,blended_E_E_difference_Hz=1000*(blend-blend_ref),
    RMS_kHz=float(rms),reference_RMS_kHz=reference["solution"]["chi192"]["rms_kHz"],
    maximum_frequency_or_splitting_difference_Hz=maximum,
    acceptance_Hz=1.,passed=bool(max(maximum,abs(gap_delta),abs(1000*(blend-blend_ref)))<1.))
(out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2),flush=True)
