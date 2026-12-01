#!/usr/bin/env python3
"""Separate J/K calibration on training TBE; sealed external evaluation."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
import qualify_tda_jk_references as r
from matrix_gfn2 import GaussianErfInteraction,ImportedTDAOperator
from scipy.optimize import minimize

q,np,OUT=r.q,r.np,r.REPORT


def mol_for(ref,basis="aug-cc-pVDZ"):
    return q.gto.M(atom=[(int(z),p) for z,p in zip(ref.atomic_numbers,ref.coordinates_bohr)],
        basis=basis,cart=True,unit="Bohr",verbose=0)


def pair_data(ref,x):
    nocc=int(np.count_nonzero(ref.occupations>1));ev,u=np.linalg.eigh(ref.overlap)
    lc=((u*np.sqrt(np.maximum(ev,0)))@u.T)@ref.coefficients
    lo,lv=lc[:,:nocc],lc[:,nocc:];nat=len(ref.atomic_numbers)
    amap=np.equal(np.arange(nat)[:,None],ref.ao_atom[None,:]).astype(float)
    tmat=np.einsum("pi,ria,qa->rpq",lo,x.reshape(-1,nocc,lc.shape[1]-nocc),lv,optimize=True)
    w=np.array([amap@(t*t)@amap.T for t in tmat])
    z=np.einsum("Ap,rp->rA",amap,np.diagonal(tmat,axis1=1,axis2=2))
    from matrix_gfn2.sf_tda import grimme_stda_atomic_hardnesses
    h=grimme_stda_atomic_hardnesses()[ref.atomic_numbers-1];average=(h[:,None]+h[None,:])/2
    distance=np.linalg.norm(ref.coordinates_bohr[:,None]-ref.coordinates_bohr[None,:],axis=2)
    gamma=1/np.sqrt(distance*distance+average**-2)
    return distance,average,gamma,2*z[:,:,None]*z[:,None,:],w


def train():
    q.lib.num_threads(8)
    protocol=json.loads((OUT/"protocol.json").read_text());rows=[];audit=[]
    for case in protocol["training"]:
      for method in protocol["methods"]:
        name=case["system"]+"_"+method.lower();src=r.TRAIN/"results"/name
        if not (src/"result.json").exists():src=src/"full_ao_retry_2"
        old=json.loads((src/"result.json").read_text());ref=q.ImportedTDAReference.from_npz(src/"reference.npz")
        backend=np.load(src/"backend_tda.npz");cached=np.load(src/"ohno_full.npz")
        assignments,_,_=r.assign_targets(mol_for(ref),ref,backend["amplitudes"],case["targets"])
        maps={m["reference_root"]:m for m in old["ohno_to_backend"] if m["reliable"]}
        for target in assignments:
            match=maps.get(target["reference_root"]);valid=target["resolved"] and match is not None
            audit.append(dict(case=name,target=target,usable=valid))
            if not valid:continue
            k=match["root"]-1;x=cached["amplitudes"][[k]]
            d,h,g,j,w=pair_data(ref,x)
            record=dict(case=name,system=case["system"],method=method,metadata_index=target["metadata_index"],
                target=target,baseline_root=k+1,baseline_error_ev=float(cached["energies_hartree"][k]*q.EV-target["tbe_ev"]),
                distance=d.ravel().tolist(),hardness=h.ravel().tolist(),gamma0=g.ravel().tolist(),
                j_weights=(q.EV*j[0]).ravel().tolist(),k_weights=(-old["exact_exchange"]*q.EV*w[0]).ravel().tolist(),
                monopole_coulomb_ev=float(q.EV*np.sum(g*j[0])))
            rows.append(record)
    def fit(joint):
        err=np.array([s["baseline_error_ev"] for s in rows]);mols={s["system"] for s in rows}
        weight=np.array([1/(len(mols)*sum(t["system"]==s["system"] for t in rows)) for s in rows])
        arrays=[tuple(np.array(s[k]) for k in ("distance","hardness","gamma0","j_weights","k_weights")) for s in rows]
        guard=np.abs(err)<=.15;limit=np.maximum(np.abs(err[guard]),.13)
        def prediction(b):
            result=[]
            for error,(d,h,g,j,k) in zip(err,arrays):
                gk=GaussianErfInteraction(30.,float(b[-1])).evaluate(d,h)
                gj=GaussianErfInteraction(30.,float(b[0])).evaluate(d,h) if joint else g
                result.append(error+j@(gj-g)+k@(gk-g))
            return np.array(result)
        def loss(b):e=prediction(b);return float(weight@(e*e))
        def guard_fn(b):e=prediction(b)[guard];return np.r_[limit-e,limit+e]
        candidates=[]
        for start in ((.3,.6),(.6,.6),(.8,.6),(.6,.8)) if joint else ((.3,),(.5,),(.7,),(.85,)):
            opt=minimize(loss,start,method="SLSQP",bounds=[(.001,np.sqrt(np.pi)/2)]*len(start),
                constraints=[dict(type="ineq",fun=guard_fn)],options=dict(ftol=1e-12,maxiter=500))
            if opt.success and min(guard_fn(opt.x),default=0)>=-1e-7:candidates.append(opt)
        if not candidates:raise RuntimeError("No feasible TBE training fit")
        opt=min(candidates,key=lambda x:x.fun)
        return dict(a=30.,b_j=float(opt.x[0]) if joint else None,b_k=float(opt.x[-1]),
            linearized_mae_ev=float(np.mean(np.abs(prediction(opt.x)))),objective=float(opt.fun))
    fits=dict(k_only=fit(False),separate_jk=fit(True))
    probes=[]
    for a in (5.,10.,20.,30.,60.,100.):
        shifts=[]
        for s in rows:
            d,h,g,j,k=(np.array(s[x]) for x in ("distance","hardness","gamma0","j_weights","k_weights"))
            b=fits["separate_jk"]
            dj=GaussianErfInteraction(a,b["b_j"]).evaluate(d,h)-GaussianErfInteraction(30,b["b_j"]).evaluate(d,h)
            dk=GaussianErfInteraction(a,b["b_k"]).evaluate(d,h)-GaussianErfInteraction(30,b["b_k"]).evaluate(d,h)
            shifts.append(float(j@dj+k@dk))
        probes.append(dict(a=a,max_fixed_vector_change_ev=max(map(abs,shifts))))
    q.write_json(OUT/"training_assignments.json",dict(assignments=audit))
    q.write_json(OUT/"training_data.json",dict(rows=rows))
    q.write_json(OUT/"frozen_profiles.json",dict(frozen_unix=time.time(),training_targets=len(rows),
        fits=fits,a_sensitivity=probes,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note="Frozen before inspecting holdout energies. J and K fitted independently against training TBE; no holdout refit."))


def params(fit,a=30.):
    return dict(coulomb_profile=GaussianErfInteraction(a,fit["b_j"]) if fit["b_j"] is not None else None,
        exchange_profile=GaussianErfInteraction(a,fit["b_k"]))


def evaluate(partition,name):
    q.lib.num_threads(8)
    profiles=json.loads((OUT/"frozen_profiles.json").read_text())["fits"]
    if partition=="training":
        src=r.TRAIN/"results"/name
        if not (src/"result.json").exists():src=src/"full_ao_retry_2"
        old=json.loads((src/"result.json").read_text());baseline=np.load(src/"ohno_full.npz")
        assignments=[s for s in json.loads((OUT/"training_data.json").read_text())["rows"] if s["case"]==name]
    else:
        src=OUT/"holdout"/name;old=json.loads((src/"result.json").read_text());baseline=np.load(src/"baseline.npz")
        assignments=old["assignments"]
    ref=q.ImportedTDAReference.from_npz(src/"reference.npz")
    window=float((ref.orbital_energies_hartree.max()-ref.orbital_energies_hartree[ref.occupations>1].max())*q.EV+1)
    folder=OUT/"evaluation"/name;folder.mkdir(parents=True,exist_ok=True)
    record=dict(case=name,partition=partition,assignments=assignments,trials=[])
    specs=[("k_only",profiles["k_only"],30.,window),("separate_jk",profiles["separate_jk"],30.,window)]
    if partition=="training":specs.extend((f"a{int(a)}",profiles["separate_jk"],a,window) for a in (10.,100.))
    elif not name.endswith("_avtz"):specs.extend((f"window{w}",profiles["separate_jk"],30.,float(w)) for w in (30,50,100))
    for label,fit,a,selected in specs:
        q.write_json(folder/"status.json",dict(stage=label,pid=os.getpid()))
        p=q.OhnoTDAParameters(old["exact_exchange"],**params(fit,a), extent_exchange_damping=0)
        result=q.imported_ohno_tda(ref,parameters=p,selection=q.ImportedTDASelection(selected),roots=32,
            tolerance_hartree=1e-9,maximum_iterations=2000,maximum_subspace=160)
        if not result.converged:raise RuntimeError("New response failed residual checks")
        no=int(sum(ref.occupations>1));nmo=ref.coefficients.shape[1]
        vectors=q.expanded(result,nmo).reshape(len(result.amplitudes),nmo,nmo)[:,:no,no:].reshape(len(result.amplitudes),-1)
        op=ImportedTDAOperator(ref,parameters=p,selection=q.ImportedTDASelection(selected))
        record["trials"].append(dict(label=label,roots_ev=(result.excitation_energies_hartree*q.EV).tolist(),
            max_residual_hartree=float(max(result.residual_norms_hartree)),
            gamma_j_min_eigenvalue=float(np.linalg.eigvalsh(op.coulomb_interaction_hartree)[0]),
            nvirtual=len(result.retained_virtual_orbitals),
            matched_to_baseline=q.assignment(vectors,baseline["amplitudes"],result.excitation_energies_hartree*q.EV,
                baseline["energies_hartree"]*q.EV)))
        np.savez_compressed(folder/(label+".npz"),amplitudes=vectors,energies_hartree=result.excitation_energies_hartree)
        q.write_json(folder/"partial.json",record)
    q.write_json(folder/"result.json",record);q.write_json(folder/"status.json",dict(stage="complete"))


def run_all():
    protocol=json.loads((OUT/"protocol.json").read_text())
    tasks=[("training",c["system"]+"_"+m.lower()) for c in protocol["training"] for m in protocol["methods"]]
    tasks.extend(("holdout",p.parent.name) for p in (OUT/"holdout").glob("*/result.json"))
    def run(task):
        partition,name=task;folder=OUT/"evaluation"/name;folder.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="8",MKL_NUM_THREADS="8")
        with (folder/"worker.log").open("w") as log:
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--partition",partition,"--case",name],
                env=env,stdout=log,stderr=subprocess.STDOUT)
        return dict(case=name,returncode=p.returncode)
    state=dict(cases=[])
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run,t) for t in tasks]
        for job in as_completed(jobs):state["cases"].append(job.result());q.write_json(OUT/"evaluation_status.json",state)
    state["complete"]=all(c["returncode"]==0 for c in state["cases"]);q.write_json(OUT/"evaluation_status.json",state)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--train",action="store_true")
    parser.add_argument("--case");parser.add_argument("--partition");args=parser.parse_args()
    try:train() if args.train else evaluate(args.partition,args.case) if args.case else run_all()
    except Exception:traceback.print_exc();raise SystemExit(1)
