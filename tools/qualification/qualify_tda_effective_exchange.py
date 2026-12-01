#!/usr/bin/env python3
"""Oracle-only response exchange scan; frozen orbitals and original Ohno J/K."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import qualify_tda_jk_references as r
from qualify_tda_jk_model import pair_data

q, np = r.q, r.np
OUT = q.ROOT / "docs/reports/tda_effective_exchange_20261022"


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((r.REPORT/"training_data.json").read_text())["rows"]
    err = np.array([x["baseline_error_ev"] for x in rows])
    slope = np.array([np.array(x["k_weights"]) @ np.array(x["gamma0"]) for x in rows])
    systems = {x["system"] for x in rows}
    weight = np.array([1/(len(systems)*sum(y["system"] == x["system"] for y in rows)) for x in rows])
    best = float(np.clip(1-(weight*err)@slope/((weight*slope)@slope), 0, 4))
    lo, hi = 0., 4.
    for e, s in zip(err, slope):
        if abs(e) <= .15 and abs(s) > 1e-12:
            bound = abs(e)+.10
            limits = sorted((1+(-bound-e)/s, 1+(bound-e)/s))
            lo, hi = max(lo, limits[0]), min(hi, limits[1])
    guarded = float(np.clip(best, lo, hi))
    scales = sorted(set([0., .5, .75, 1., 1.25, 1.5, 2., round(best, 8), round(guarded, 8)]))
    record = dict(created_unix=time.time(), model="original Ohno for J and K; ax_response=lambda*ax_ground",
        scales=scales, bounds=[0., 4.], training_molecule_weighted_linearized_mse_optimum=best,
        training_guarded_linearized_optimum=guarded, guard_interval=[lo, hi],
        guard="Training baseline |error|<=0.15 eV: absolute error increase at most 0.10 eV",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note="Exploratory sensitivity on previously used QUEST sets, not a fresh blind validation. No production defaults changed.",
        slope_records=[dict(case=x["case"],target=x["metadata_index"],family=x["target"]["family"],
            baseline_error_ev=float(e),derivative_ev_per_lambda=float(s)) for x,e,s in zip(rows,err,slope)])
    q.write_json(OUT/"protocol.json", record)
    return record


def run_case(partition, name):
    q.lib.num_threads(4)
    protocol=json.loads((OUT/"protocol.json").read_text())
    if partition=="training":
        src=r.TRAIN/"results"/name
        if not (src/"result.json").exists():src=src/"full_ao_retry_2"
        old=json.loads((src/"result.json").read_text());base=np.load(src/"ohno_full.npz")
        data=json.loads((r.REPORT/"training_data.json").read_text())["rows"]
        targets=[dict(x["target"],baseline_root=x["baseline_root"],baseline_error_ev=x["baseline_error_ev"])
                 for x in data if x["case"]==name]
    else:
        src=r.REPORT/"holdout"/name;old=json.loads((src/"result.json").read_text());base=np.load(src/"baseline.npz")
        targets=[dict(x,baseline_root=x["reference_root"],baseline_error_ev=
            old["roots_ev"][x["reference_root"]-1]-x["tbe_ev"] if x["resolved"] else None) for x in old["assignments"]]
    targets=[t for t in targets if t["resolved"]]
    reference=q.ImportedTDAReference.from_npz(src/"reference.npz")
    nocc=int(sum(reference.occupations>1));nvir=int(sum(reference.occupations<1));nmo=nocc+nvir
    window=float((reference.orbital_energies_hartree.max()-reference.orbital_energies_hartree[reference.occupations>1].max())*q.EV+1)
    folder=OUT/"cases"/name;folder.mkdir(parents=True,exist_ok=True)
    roots=min(32,max(t["baseline_root"] for t in targets)+12)
    record=dict(case=name,partition=partition,ax_ground=old["exact_exchange"],targets=targets,
        nvirtual=nvir,roots_requested=roots,trials=[])
    baseline=base["amplitudes"]
    for scale in protocol["scales"]:
        q.write_json(folder/"status.json",dict(scale=scale,pid=os.getpid()))
        if scale==1.:
            energies=base["energies_hartree"]*q.EV;vectors=baseline
            residual=None
        else:
            result=q.imported_ohno_tda(reference,parameters=q.OhnoTDAParameters(scale*old["exact_exchange"], extent_exchange_damping=0),
                selection=q.ImportedTDASelection(window),roots=roots,tolerance_hartree=1e-9,
                maximum_iterations=2000,maximum_subspace=max(80,4*roots+8))
            if not result.converged or result.discarded_virtual_count:raise RuntimeError("Full-space response failed")
            vectors=q.expanded(result,nmo).reshape(len(result.amplitudes),nmo,nmo)[:,:nocc,nocc:].reshape(len(result.amplitudes),-1)
            energies=result.excitation_energies_hartree*q.EV
            residual=float(max(result.residual_norms_hartree))
        matches=q.assignment(vectors,baseline,energies,base["energies_hartree"]*q.EV)
        output=[]
        for target in targets:
            m=next((m for m in matches if m["reference_root"]==target["baseline_root"] and m["reliable"]),None)
            output.append(dict(metadata_index=target["metadata_index"],resolved=m is not None,
                match=m,energy_ev=float(energies[m["root"]-1]) if m else None,
                error_ev=float(energies[m["root"]-1]-target["tbe_ev"]) if m else None))
        record["trials"].append(dict(scale=scale,ax_response=scale*old["exact_exchange"],max_residual_hartree=residual,
            baseline_cached=scale==1.,targets=output,negative_root_count=int(sum(energies<0))))
        q.write_json(folder/"partial.json",record)
    # Hellmann-Feynman derivative at the original response, independently of the scan.
    d,h,g,j,w=pair_data(reference,baseline[[t["baseline_root"]-1 for t in targets]])
    record["baseline_slopes_ev_per_lambda"]=(-old["exact_exchange"]*q.EV*np.einsum("rAB,AB->r",w,g)).tolist()
    q.write_json(folder/"result.json",record);q.write_json(folder/"status.json",dict(complete=True))


def run_all():
    freeze()
    original=json.loads((r.REPORT/"protocol.json").read_text())
    tasks=[(part,c["system"]+"_"+m.lower()) for part in ("training","holdout")
           for c in original[part] for m in original["methods"]]
    state=dict(cases=[])
    def worker(task):
        part,name=task;folder=OUT/"cases"/name;folder.mkdir(parents=True,exist_ok=True)
        with (folder/"worker.log").open("w") as log:
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--partition",part,"--case",name],
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4"))
        return dict(case=name,returncode=proc.returncode)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job in as_completed([pool.submit(worker,t) for t in tasks]):
            state["cases"].append(job.result());q.write_json(OUT/"status.json",state)
    state["complete"]=len(state["cases"])==len(tasks) and all(c["returncode"]==0 for c in state["cases"])
    q.write_json(OUT/"status.json",state)


if __name__=="__main__":
    if not platform.node().startswith("oracle"):raise SystemExit("Run calculations on Oracle")
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--case");parser.add_argument("--partition")
    args=parser.parse_args()
    try:run_case(args.partition,args.case) if args.case else run_all()
    except Exception:traceback.print_exc();raise SystemExit(1)
