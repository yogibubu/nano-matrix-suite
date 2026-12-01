#!/usr/bin/env python3
"""Joint short-range response exchange / 100% tail study on Oracle.

Training proposes and selects all pairs; external energies never enter selection.
Original orbitals, Ohno Coulomb, and full virtual spaces remain fixed.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,math,os,platform,subprocess,sys,time,traceback
from pathlib import Path
from scipy.sparse.linalg import LinearOperator,eigsh
import qualify_tda_long_range_exchange as lr

q,np,r=lr.q,lr.np,lr.r
OUT=q.ROOT/"docs/reports/tda_joint_range_exchange_20261022"
OMEGAS=[0.,.005,.01,.02,.04]


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=json.loads((r.REPORT/"training_data.json").read_text())["rows"]
    systems={x["system"] for x in rows}
    weights=np.array([1/(len(systems)*sum(y["system"]==x["system"] for y in rows)) for x in rows])
    proposals=[];specs=[]
    for omega in OMEGAS:
        slopes=[];intercepts=[];errors=[]
        for x in rows:
            g,k=np.array(x["gamma0"]),np.array(x["k_weights"])
            a=.25 if x["method"]=="PBE0" else .2
            glr=g*np.array([math.erf(omega/v) for v in g])
            k0=k@g;klr=(k/a)@glr
            intercepts.append(x["baseline_error_ev"]-k0+klr)
            slopes.append(k0-a*klr);errors.append(x["baseline_error_ev"])
        slope=np.array(slopes);intercept=np.array(intercepts)
        roots=-intercept/slope;order=np.argsort(roots);w=weights*np.abs(slope)
        best=float(np.clip(roots[order][np.searchsorted(np.cumsum(w[order]),w.sum()/2)],0.,4.))
        lo,hi=0.,4.
        for e,c,s in zip(errors,intercept,slope):
            if abs(e)<=.15:
                bound=abs(e)+.1;l,h=sorted(((-bound-c)/s,(bound-c)/s))
                lo,hi=max(lo,l),min(hi,h)
        candidates=[best,max(0.,best-.08),min(4.,best+.08)]
        if lo<=hi:
            # Interior guard point; exact rediagonalization still decides feasibility.
            pad=min(.002,(hi-lo)/4)
            candidates.append(float(np.clip(best,lo+pad,hi-pad)))
        candidates=sorted(set(round(v,8) for v in candidates))
        proposals.append(dict(omega=omega,linearized_mae_optimum=best,guard_interval=[lo,hi],candidates=candidates))
        specs.extend(dict(label=f"w{omega:g}_l{v:.8f}",omega=omega,scale=v) for v in candidates)
    q.write_json(OUT/"protocol.json",dict(created_unix=time.time(),specs=specs,proposals=proposals,
        formula="gammaK=gammaOhno*(lambda*aGS+(1-lambda*aGS)*erf(omega/gammaOhno))",
        selection="Per-omega minimum molecule-weighted training MAE after full rediagonalization; full target coverage required. Also retain best profile satisfying all training accurate-state guards.",
        note="Training-only selection on reused QUEST data; external set reused, not a fresh blind test; no production changes",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def run_case(partition,name):
    q.lib.num_threads(4)
    ref,old,base,targets=lr.load(partition,name)
    specs=json.loads((OUT/("protocol.json" if partition=="training" else "frozen_pairs.json")).read_text())["specs"]
    window=float((ref.orbital_energies_hartree.max()-ref.orbital_energies_hartree[ref.occupations>1].max())*q.EV+1)
    op0=lr.ImportedTDAOperator(ref,parameters=q.OhnoTDAParameters(1., extent_exchange_damping=0),selection=q.ImportedTDASelection(window))
    ev,u=np.linalg.eigh(ref.overlap);lc=((u*np.sqrt(np.maximum(ev,0)))@u.T)@ref.coefficients[:,op0.virtual]
    qvv=np.array([lc[ref.ao_atom==a].T@lc[ref.ao_atom==a] for a in range(len(ref.atomic_numbers))])
    gamma=op0.exchange_interaction_hartree
    roots=min(32,max(t["baseline_root"] for t in targets)+12)
    folder=OUT/partition/name;folder.mkdir(parents=True,exist_ok=True)
    record=dict(case=name,partition=partition,targets=targets,trials=[],nvirtual=len(op0.virtual))
    random=np.random.default_rng(0).standard_normal(op0.dimension)
    diagonal_j=np.sum(op0._qov*op0._gamma_qov,axis=0)
    for spec in specs:
        q.write_json(folder/"status.json",spec)
        ax=spec["scale"]*old["exact_exchange"]
        erf=np.fromiter((math.erf(spec["omega"]/float(x)) for x in gamma.flat),float,count=gamma.size).reshape(gamma.shape)
        effective=gamma*(ax+(1-ax)*erf)
        op=copy.copy(op0);op._screened_qvv=np.einsum("AB,Bab->Aab",effective,qvv,optimize=True)
        dk=np.einsum("Ai,Aa->ia",np.diagonal(op._qoo,axis1=1,axis2=2),np.diagonal(op._screened_qvv,axis1=1,axis2=2)).ravel()
        op.diagonal_hartree=op._gaps+2*diagonal_j-dk
        lin=LinearOperator((op.dimension,op.dimension),matvec=op.apply,matmat=op.apply_block,dtype=float)
        e,v=eigsh(lin,k=roots,which="SA",ncv=min(op.dimension,max(80,4*roots+8)),tol=1e-10,maxiter=2000,v0=random)
        idx=np.argsort(e);e,v=e[idx],v[:,idx]
        residual=float(np.max(np.linalg.norm(op.apply_block(v)-v*e,axis=0)))
        if residual>1e-9 or not np.allclose(v.T@v,np.eye(roots),atol=1e-8,rtol=0):raise RuntimeError("Response did not converge")
        matches=q.assignment(v.T,base["amplitudes"],e*q.EV,base["energies_hartree"]*q.EV)
        output=[]
        for t in targets:
            m=next((m for m in matches if m["reference_root"]==t["baseline_root"] and m["reliable"]),None)
            energy=float(e[m["root"]-1]*q.EV) if m else None
            output.append(dict(target=t["metadata_index"],resolved=m is not None,match=m,
                energy_ev=energy,error_ev=energy-t["tbe_ev"] if m else None))
        record["trials"].append(dict(**spec,targets=output,max_residual_hartree=residual,
            gamma_k_min_eigenvalue_hartree=float(np.linalg.eigvalsh(effective)[0]),negative_root_count=int(sum(e<0))))
        q.write_json(folder/"partial.json",record)
    q.write_json(folder/"result.json",record)


def pool(partition):
    original=json.loads((r.REPORT/"protocol.json").read_text())
    names=[c["system"]+"_"+m.lower() for c in original[partition] for m in original["methods"]]
    state=dict(cases=[])
    def worker(name):
        folder=OUT/partition/name;folder.mkdir(parents=True,exist_ok=True)
        with (folder/"worker.log").open("w") as log:
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--partition",partition,"--case",name],
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4"))
        return dict(case=name,returncode=proc.returncode)
    with ThreadPoolExecutor(max_workers=8) as workers:
        for job in as_completed([workers.submit(worker,n) for n in names]):
            state["cases"].append(job.result());q.write_json(OUT/(partition+"_status.json"),state)
    state["complete"]=len(state["cases"])==len(names) and all(x["returncode"]==0 for x in state["cases"])
    q.write_json(OUT/(partition+"_status.json"),state)
    if not state["complete"]:raise RuntimeError("Some study cases failed")


def select():
    specs=json.loads((OUT/"protocol.json").read_text())["specs"];scores=[]
    cases=[json.loads(p.read_text()) for p in (OUT/"training").glob("*/result.json")]
    for spec in specs:
        errs=[];guards=[];resolved=True;molecules={}
        for case in cases:
            trial=next(t for t in case["trials"] if t["label"]==spec["label"])
            for target,pred in zip(case["targets"],trial["targets"]):
                if not pred["resolved"]:resolved=False;continue
                e=abs(pred["error_ev"]);errs.append(e)
                molecules.setdefault(case["case"].rsplit("_",1)[0],[]).append(e)
                if abs(target["baseline_error_ev"])<=.15 and e-abs(target["baseline_error_ev"])>.1000001:
                    guards.append(dict(case=case["case"],target=target["metadata_index"]))
        scores.append(dict(**spec,full_coverage=resolved,n=len(errs),mae_ev=float(np.mean(errs)),
            molecule_weighted_mae_ev=float(np.mean([np.mean(v) for v in molecules.values()])),guard_failures=guards))
    best=[min((x for x in scores if x["omega"]==w and x["full_coverage"]),key=lambda x:x["molecule_weighted_mae_ev"]) for w in OMEGAS]
    safe=[x for x in scores if x["full_coverage"] and not x["guard_failures"]]
    if safe:best.append(min(safe,key=lambda x:x["molecule_weighted_mae_ev"]))
    labels={x["label"] for x in best}
    q.write_json(OUT/"training_scores.json",dict(scores=scores))
    q.write_json(OUT/"frozen_pairs.json",dict(frozen_unix=time.time(),specs=[s for s in specs if s["label"] in labels],
        selected_training_scores=best,note="Selected exclusively from full-space training rediagonalizations, before joint-study external calculations."))


if __name__=="__main__":
    if not platform.node().startswith("oracle"):raise SystemExit("Run on Oracle")
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--partition");p.add_argument("--case");a=p.parse_args()
    try:
        if a.case:run_case(a.partition,a.case)
        else:freeze();pool("training");select();pool("holdout")
    except Exception:traceback.print_exc();raise SystemExit(1)
