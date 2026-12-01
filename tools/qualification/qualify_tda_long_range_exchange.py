#!/usr/bin/env python3
"""Oracle experiment: lambda=.9 and 100% asymptotic semiempirical exchange.

Split the original softened Coulomb through its Gaussian integral:
gamma_LR=erf(omega*sqrt(R**2+eta**-2))*gamma0; gamma_SR=gamma0-gamma_LR.
The coefficients are a_SR=.9*a_GS and a_LR=1, including finite onsite LR.
This diagnostic does not change production defaults or request backend ERIs.
"""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,math,os,platform,subprocess,sys,time,traceback
from pathlib import Path
from scipy.sparse.linalg import LinearOperator,eigsh
import qualify_tda_jk_references as r
from matrix_gfn2 import ImportedTDAOperator

q,np=r.q,r.np
OUT=q.ROOT/"docs/reports/tda_long_range_exchange_20261022"
OMEGAS=[0.,.005,.01,.02,.05,.1,.2]
TAIL_ONLY=False


def load(partition,name):
    if partition=="training":
        src=r.TRAIN/"results"/name
        if not (src/"result.json").exists():src=src/"full_ao_retry_2"
        old=json.loads((src/"result.json").read_text());base=np.load(src/"ohno_full.npz")
        rows=json.loads((r.REPORT/"training_data.json").read_text())["rows"]
        targets=[dict(x["target"],baseline_root=x["baseline_root"],baseline_error_ev=x["baseline_error_ev"])
                 for x in rows if x["case"]==name]
    else:
        src=r.REPORT/"holdout"/name;old=json.loads((src/"result.json").read_text());base=np.load(src/"baseline.npz")
        targets=[dict(x,baseline_root=x["reference_root"],baseline_error_ev=old["roots_ev"][x["reference_root"]-1]-x["tbe_ev"])
                 for x in old["assignments"] if x["resolved"]]
    return q.ImportedTDAReference.from_npz(src/"reference.npz"),old,base,targets


def run_case(partition,name):
    q.lib.num_threads(4)
    ref,old,base,targets=load(partition,name);ax=.9*old["exact_exchange"]
    nv=int(sum(ref.occupations<1))
    window=float((ref.orbital_energies_hartree.max()-ref.orbital_energies_hartree[ref.occupations>1].max())*q.EV+1)
    selection=q.ImportedTDASelection(window)
    original=ImportedTDAOperator(ref,parameters=q.OhnoTDAParameters(1., extent_exchange_damping=0),selection=selection)
    constant=ImportedTDAOperator(ref,parameters=q.OhnoTDAParameters(ax, extent_exchange_damping=0),selection=selection)
    se,su=np.linalg.eigh(ref.overlap);lc=((su*np.sqrt(np.maximum(se,0)))@su.T)@ref.coefficients[:,original.virtual]
    qvv=np.array([lc[ref.ao_atom==a].T@lc[ref.ao_atom==a] for a in range(len(ref.atomic_numbers))])
    gamma=original.exchange_interaction_hartree
    # d_AB=1/gamma0_AB=sqrt(R_AB**2+eta_AB**-2).
    softened_distance=1/gamma
    if TAIL_ONLY:
        softened_distance=np.linalg.norm(ref.coordinates_bohr[:,None]-ref.coordinates_bohr[None,:],axis=2)
    roots=min(32,max(t["baseline_root"] for t in targets)+12)
    folder=OUT/"cases"/name;folder.mkdir(parents=True,exist_ok=True)
    record=dict(case=name,partition=partition,ax_ground=old["exact_exchange"],a_sr=ax,a_lr=1.,
        targets=targets,nvirtual=nv,roots_requested=roots,trials=[])
    random=np.random.default_rng(0).standard_normal(original.dimension)
    for omega in OMEGAS:
        q.write_json(folder/"status.json",dict(omega_bohr_inverse=omega,pid=os.getpid()))
        erf=np.fromiter((math.erf(omega*float(x)) for x in softened_distance.flat),float,count=gamma.size).reshape(gamma.shape)
        effective=gamma*(ax+(1-ax)*erf)
        op=copy.copy(original)
        op.exchange_interaction_hartree=effective
        op._screened_qvv=np.einsum("AB,Bab->Aab",effective,qvv,optimize=True)
        diagonal_j=np.sum(op._qov*op._gamma_qov,axis=0)
        diagonal_k=np.einsum("Ai,Aa->ia",np.diagonal(op._qoo,axis1=1,axis2=2),
            np.diagonal(op._screened_qvv,axis1=1,axis2=2)).ravel()
        op.diagonal_hartree=op._gaps+2*diagonal_j-diagonal_k
        zero_difference=float(np.max(np.abs(op.apply(random)-constant.apply(random)))) if omega==0 else None
        if zero_difference is not None and zero_difference>1e-11:raise RuntimeError("omega=0 failed constant-exchange identity")
        linear=LinearOperator((op.dimension,op.dimension),matvec=op.apply,matmat=op.apply_block,dtype=float)
        energies,vectors=eigsh(linear,k=roots,which="SA",ncv=min(op.dimension,max(80,4*roots+8)),
            tol=1e-10,maxiter=2000,v0=random)
        order=np.argsort(energies);energies=energies[order];vectors=vectors[:,order]
        residual=float(np.max(np.linalg.norm(op.apply_block(vectors)-vectors*energies,axis=0)))
        if residual>1e-9 or not np.allclose(vectors.T@vectors,np.eye(roots),atol=1e-8,rtol=0):
            raise RuntimeError("Response eigenvector check failed")
        matches=q.assignment(vectors.T,base["amplitudes"],energies*q.EV,base["energies_hartree"]*q.EV)
        output=[]
        for target in targets:
            m=next((m for m in matches if m["reference_root"]==target["baseline_root"] and m["reliable"]),None)
            e=float(energies[m["root"]-1]*q.EV) if m else None
            output.append(dict(metadata_index=target["metadata_index"],resolved=m is not None,
                match=m,energy_ev=e,error_ev=e-target["tbe_ev"] if m else None))
        record["trials"].append(dict(omega_bohr_inverse=omega,targets=output,
            max_residual_hartree=residual,constant_identity_max_error_hartree=zero_difference,
            effective_exchange_min_eigenvalue_hartree=float(np.linalg.eigvalsh(effective)[0]),
            onsite_exchange_fractions=np.diag(effective/gamma).tolist(),
            negative_root_count=int(sum(energies<0))))
        q.write_json(folder/"partial.json",record)
    q.write_json(folder/"result.json",record);q.write_json(folder/"status.json",dict(complete=True))


def run_all():
    OUT.mkdir(parents=True,exist_ok=True)
    q.write_json(OUT/"protocol.json",dict(created_unix=time.time(),scale=.9,omegas_bohr_inverse=OMEGAS,
        mode="onsite_preserving_tail_control" if TAIL_ONLY else "softened_range_split",
        formula="gammaK=gammaOhno*(aSR+(1-aSR)*erf(omega*R)); aSR=0.9*aGS" if TAIL_ONLY else
            "gammaK=gammaOhno*(aSR+(1-aSR)*erf(omega/gammaOhno)); aSR=0.9*aGS; aLR=1",
        derivation="Phenomenological control: preserve onsite exchange and change only the interatomic tail; not an exact HF ERI partition" if TAIL_ONLY else
            "gammaOhno=(2/sqrt(pi))*integral_0^infinity exp(-u^2*(R^2+eta^-2))du; LR integrates 0..omega",
        onsite="Exactly aSR; LR component zero onsite" if TAIL_ONLY else
            "Finite LR onsite retained: a_eff(0)=aSR+(1-aSR)*erf(omega/eta_A)",
        note="Exploratory reuse of existing QUEST sets; no refitting to external energies; no production change",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    protocol=json.loads((r.REPORT/"protocol.json").read_text())
    tasks=[(part,c["system"]+"_"+m.lower()) for part in ("training","holdout") for c in protocol[part] for m in protocol["methods"]]
    state=dict(cases=[])
    def worker(task):
        part,name=task;folder=OUT/"cases"/name;folder.mkdir(parents=True,exist_ok=True)
        with (folder/"worker.log").open("w") as log:
            command=[sys.executable,str(Path(__file__).resolve()),"--partition",part,"--case",name]
            if TAIL_ONLY:command.append("--tail-only")
            p=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4"))
        return dict(case=name,returncode=p.returncode)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job in as_completed([pool.submit(worker,t) for t in tasks]):
            state["cases"].append(job.result());q.write_json(OUT/"status.json",state)
    state["complete"]=len(state["cases"])==len(tasks) and all(x["returncode"]==0 for x in state["cases"])
    q.write_json(OUT/"status.json",state)


if __name__=="__main__":
    if not platform.node().startswith("oracle"):raise SystemExit("Run calculations on Oracle")
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--case");p.add_argument("--partition");p.add_argument("--tail-only",action="store_true");args=p.parse_args()
    if args.tail_only:
        TAIL_ONLY=True;OUT=q.ROOT/"docs/reports/tda_exchange_tail_control_20261022";OMEGAS=[0.,.005,.02,.05,.1]
    try:run_case(args.partition,args.case) if args.case else run_all()
    except Exception:traceback.print_exc();raise SystemExit(1)
