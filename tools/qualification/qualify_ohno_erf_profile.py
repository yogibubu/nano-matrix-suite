#!/usr/bin/env python3
"""Two-parameter Gaussian + erf/R exchange profile, qualification only."""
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
import traceback

import qualify_ohno_radial_tuning as radial
from scipy.optimize import minimize
from scipy.special import erf

tail,q,np=radial.tail,radial.q,radial.np
OUT=tail.OUTPUT/"erf_profile"
SQRTPI=np.sqrt(np.pi)


def profile(t,eta,parameters,gradient=False):
    loga,b=parameters
    a=np.exp(loga)
    g=np.exp(-a*t*t)
    coulomb=np.divide(erf(b*t),t,out=np.full_like(t,2*b/SQRTPI),where=t!=0)
    value=eta*((1-2*b/SQRTPI)*g+coulomb)
    if not gradient:
        return value
    dloga=-eta*(1-2*b/SQRTPI)*a*t*t*g
    db=eta*2/SQRTPI*(np.exp(-(b*t)**2)-g)
    return value,np.stack((dloga,db),axis=-1)


def fit(data,excluded=None,guarded=True):
    keep=np.array([r["system"]!=excluded for r in data["rows"]])
    rows=[r for r,k in zip(data["rows"],keep) if k]
    matrix=data["matrix"][keep]
    error=np.array([r["baseline_error_ev"] for r in rows])
    molecules={r["system"] for r in rows}
    weight=np.array([1/(len(molecules)*sum(s["system"]==r["system"] for s in rows)) for r in rows])
    guard=np.abs(error)<=.15
    limit=np.maximum(np.abs(error[guard]),.13)
    def predictions(p):
        gamma,dgamma=profile(data["t"],data["eta"],p,True)
        return error+matrix@(gamma-data["gamma0"]),matrix@dgamma
    def fun(p):
        e,_=predictions(p)
        return float(np.dot(weight,e*e))
    def jac(p):
        e,j=predictions(p)
        return 2*j.T@(weight*e)
    def constraint(p):
        e,_=predictions(p)
        return np.r_[limit-e[guard],limit+e[guard]]
    def constraint_jac(p):
        _,j=predictions(p)
        return np.vstack((-j[guard],j[guard]))
    candidates=[]
    for a,b in ((.8,.5),(.3,.7),(2.,.5),(3.,.3)):
        result=minimize(fun,[np.log(a),b],jac=jac,method="SLSQP",
            bounds=((-7,6),(.001,SQRTPI/2)),
            constraints=[dict(type="ineq",fun=constraint,jac=constraint_jac)] if guarded else (),
            options=dict(ftol=1e-12,maxiter=500))
        violation=float(max(0,-np.min(constraint(result.x)))) if guarded else 0.
        if result.success and violation<1e-7:
            candidates.append((fun(result.x),result.x))
    if not candidates:
        raise RuntimeError(f"No feasible two-parameter fit: excluded={excluded}, guarded={guarded}")
    objective,parameters=min(candidates,key=lambda x:x[0])
    prediction,_=predictions(parameters)
    return dict(excluded_molecule=excluded,guarded=guarded,
        a=float(np.exp(parameters[0])),b=float(parameters[1]),parameters=parameters.tolist(),
        training_states=len(rows),guarded_training_states=int(sum(guard)) if guarded else 0,
        linearized_mae_ev=float(np.mean(np.abs(prediction))),objective=objective,
        maximum_guarded_error_ev=float(np.max(np.abs(prediction[guard]))))


def prepare():
    q.lib.num_threads(8)
    OUT.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((tail.BASE/"summary.json").read_text())
    cases=[c["case"] for c in baseline["cases"]]
    blocks=[];rows=[];tall=[];etas=[];gamma0=[]
    for case in cases:
        src,old,ref,cached,op,lo,lv,amap,qvv,t,gamma=radial.components(case)
        selected=[s for s in baseline["paired_lowest_six"] if s["case"]==case]
        x=cached["amplitudes"][[s["ohno_root"]-1 for s in selected]].reshape(-1,*op.shape)
        transition=np.einsum("pi,ria,qa->rpq",lo,x,lv,optimize=True)
        weights=np.array([amap@(v*v)@amap.T for v in transition]).reshape(len(x),-1)
        blocks.append(-old["exact_exchange"]*q.EV*weights)
        tall.extend(t.ravel());etas.extend((gamma*np.sqrt(1+t*t)).ravel());gamma0.extend(gamma.ravel())
        rows.extend(dict(case=case,system=old["system"],backend_root=s["backend_root"],
            baseline_error_ev=s["ohno_minus_backend_ev"]) for s in selected)
    matrix=np.zeros((len(rows),len(tall)))
    row_start=col_start=0
    for block in blocks:
        nr,nc=block.shape;matrix[row_start:row_start+nr,col_start:col_start+nc]=block
        row_start+=nr;col_start+=nc
    data=dict(rows=rows,matrix=matrix,t=np.array(tall),eta=np.array(etas),gamma0=np.array(gamma0))
    fits=dict(guarded_global=fit(data),unconstrained_global=fit(data,guarded=False),
        leave_one_molecule_out={m:fit(data,m) for m in sorted({r["system"] for r in rows})})
    q.write_json(OUT/"fits.json",fits)
    q.write_json(OUT/"protocol.json",dict(
        formula="gamma_K=eta_AB*((1-2*b/sqrt(pi))*exp(-a*t^2)+erf(b*t)/t), t=eta_AB*R",
        onsite="gamma_K(0)=eta_AB; evaluate erf(b*t)/t as 2*b/sqrt(pi) at t=0",
        domain="a>0, 0<b<=sqrt(pi)/2; guarantees positivity, monotonic decrease and 1/R asymptote",
        target="90 existing same-orbital backend TDA comparisons; equal weight per molecule",
        guard="Protect baseline |error|<=0.15 eV; linear fit bound max(|baseline error|,0.13 eV)",
        validation="LOMO excludes both functionals of one molecule; actual response is rediagonalized",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    return cases


def calculate(case):
    q.lib.num_threads(8)
    folder=OUT/"results"/case;folder.mkdir(parents=True,exist_ok=True)
    src,old,ref,cached,base,lo,lv,amap,qvv,t,gamma=radial.components(case)
    eta=gamma*np.sqrt(1+t*t)
    backend=np.load(src/"backend_tda.npz")
    fits=json.loads((OUT/"fits.json").read_text())
    record=dict(case=case,trials=[])
    for label,result in (("guarded_global",fits["guarded_global"]),
        ("unconstrained_global",fits["unconstrained_global"]),
        ("withheld_prediction",fits["leave_one_molecule_out"][old["system"]])):
        q.write_json(folder/"status.json",dict(stage=label,pid=os.getpid()))
        op=tail.variant(base,profile(t,eta,np.array(result["parameters"])),qvv)
        values,x,residuals,gram=tail.solve(op)
        np.savez_compressed(folder/(label+".npz"),energies_hartree=values,amplitudes=x,residuals_hartree=residuals)
        record["trials"].append(dict(label=label,a=result["a"],b=result["b"],
            max_residual_hartree=float(max(residuals)),gram_error=gram,
            matched_to_backend=q.assignment(x,backend["amplitudes"],values*q.EV,backend["energies_hartree"]*q.EV)))
        q.write_json(folder/"partial.json",record)
    q.write_json(folder/"result.json",record)
    q.write_json(folder/"status.json",dict(stage="complete",pid=os.getpid()))


def run_all():
    cases=prepare()
    def run(case):
        folder=OUT/"results"/case;folder.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="8",MKL_NUM_THREADS="8")
        with (folder/"worker.log").open("w") as stream:
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--case",case],
                env=env,stdout=stream,stderr=subprocess.STDOUT)
        return dict(case=case,returncode=p.returncode)
    status=dict(cases=[])
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(run,case) for case in cases]
        for future in as_completed(futures):
            status["cases"].append(future.result());q.write_json(OUT/"run_status.json",status)
    status["complete"]=all(c["returncode"]==0 for c in status["cases"])
    q.write_json(OUT/"run_status.json",status)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--case")
    args=parser.parse_args()
    if not platform.node().startswith("oracle"):
        raise SystemExit("Run this numerical qualification on Oracle")
    try:
        calculate(args.case) if args.case else run_all()
    except Exception:
        traceback.print_exc();raise SystemExit(1)
