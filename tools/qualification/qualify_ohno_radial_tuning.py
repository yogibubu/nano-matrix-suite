#!/usr/bin/env python3
"""Constrained radial tuning with molecular leave-one-out prediction on Oracle.

Fit a universal reduced-distance profile, then rediagonalize the response.
No production changes, source-orbital shifts, SCF or new backend ERIs.
"""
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

import qualify_ohno_exchange_tail as tail
from scipy.optimize import minimize

q, np = tail.q, tail.np
OUT = tail.OUTPUT / "radial_tuning"
CENTERS = np.array([.8, 1.6, 2.7, 4.2])
WIDTHS = np.array([.5, .7, 1., 1.5])
SMOOTHNESS = .005
GUARD_SELECTION_EV = .15
GUARD_FLOOR_EV = .13


def basis(t):
    t = np.asarray(t)[...,None]
    peak = (CENTERS + np.sqrt(CENTERS**2 + 8*WIDTHS**2))/2
    normalization = (peak/CENTERS)**2*np.exp(-.5*((peak-CENTERS)/WIDTHS)**2)
    d = t-CENTERS
    g = np.exp(-.5*(d/WIDTHS)**2)/(CENTERS**2*normalization)
    phi = t*t*g
    first = g*(2*t-t*t*d/WIDTHS**2)
    second = g*(2-4*t*d/WIDTHS**2+t*t*(d*d/WIDTHS**4-1/WIDTHS**2))
    return phi,first,second


def components(case):
    src = tail.source_path(case)
    old = json.loads((src/"result.json").read_text())
    ref = q.ImportedTDAReference.from_npz(src/"reference.npz")
    cached = np.load(src/"ohno_full.npz")
    no, ax = old["noccupied"],old["exact_exchange"]
    cutoff = float((ref.orbital_energies_hartree.max()-ref.orbital_energies_hartree[no-1])*q.EV+1)
    op = tail.ImportedTDAOperator(ref,parameters=q.OhnoTDAParameters(ax, extent_exchange_damping=0),
        selection=q.ImportedTDASelection(cutoff))
    ev,u=np.linalg.eigh(ref.overlap)
    lc=((u*np.sqrt(ev))@u.T)@ref.coefficients
    lo,lv=lc[:,:no],lc[:,no:]
    nat=len(ref.atomic_numbers)
    amap=np.equal(np.arange(nat)[:,None],ref.ao_atom[None,:]).astype(float)
    qvv=np.array([lv[ref.ao_atom==a].T@lv[ref.ao_atom==a] for a in range(nat)])
    eta=tail.grimme_stda_atomic_hardnesses()[ref.atomic_numbers-1]
    mean_eta=(eta[:,None]+eta[None,:])/2
    distance=np.linalg.norm(ref.coordinates_bohr[:,None]-ref.coordinates_bohr[None,:],axis=2)
    t=mean_eta*distance
    gamma=mean_eta/np.sqrt(1+t*t)
    return src,old,ref,cached,op,lo,lv,amap,qvv,t,gamma


def fit(rows, excluded=None):
    training=[r for r in rows if r["system"]!=excluded]
    jac=np.array([r["derivatives_ev"] for r in training])
    error=np.array([r["baseline_error_ev"] for r in training])
    molecules=sorted({r["system"] for r in training})
    weight=np.array([1/(len(molecules)*sum(s["system"]==r["system"] for s in training)) for r in training])
    grid=np.linspace(0,16,1601)
    p,dp,ddp=basis(grid)
    penalty=SMOOTHNESS*(ddp.T@ddp)*.01+1e-4*np.eye(4)
    def objective(a):
        residual=error+jac@a
        return float(np.dot(weight,residual*residual)+a@penalty@a)
    def gradient(a):
        return 2*jac.T@(weight*(error+jac@a))+2*penalty@a
    guard=np.abs(error)<=GUARD_SELECTION_EV
    limits=np.maximum(np.abs(error[guard]),GUARD_FLOOR_EV)
    # Linear inequalities A a <= b: positive profile, bounded amplitude,
    # monotonic gamma(t), and unchanged accuracy envelope of good states.
    def constraints(points):
        p,dp,_=basis(points)
        h=points/(1+points*points)
        a=np.vstack((-p,p,dp-h[:,None]*p,jac[guard],-jac[guard]))
        b=np.concatenate((np.full(len(p),.75),np.full(len(p),.75),h,
            limits-error[guard],limits+error[guard]))
        return a,b
    coeff=np.zeros(4)
    for refinement in range(6):
        a,b=constraints(grid)
        result=minimize(objective,coeff,jac=gradient,method="SLSQP",
            constraints=[dict(type="ineq",fun=lambda x:b-a@x,jac=lambda x:-a)],
            options=dict(ftol=1e-12,maxiter=1000))
        coeff=result.x
        if not result.success or np.max(a@coeff-b)>1e-7:
            raise RuntimeError(f"Radial fit failed: {excluded}/{result.message}")
        fine=np.linspace(0,20,20001)
        fp,fd,_=basis(fine)
        factor=1+fp@coeff
        derivative=fd@coeff-fine/(1+fine*fine)*factor
        violating=np.flatnonzero(derivative>1e-9)
        if not len(violating):
            break
        grid=np.unique(np.r_[grid,fine[violating]])
    else:
        raise RuntimeError("Unable to certify monotonic radial profile on the dense verification grid")
    predicted=error+jac@coeff
    return dict(excluded_molecule=excluded,coefficients=coeff.tolist(),
        training_states=len(training),guarded_training_states=int(sum(guard)),
        linearized_mae_ev=float(np.mean(np.abs(predicted))),
        profile_min=float(factor.min()),profile_max=float(factor.max()),
        maximum_monotonicity_residual=float(derivative.max()),
        objective=objective(coeff),refinements=refinement)


def prepare():
    q.lib.num_threads(8)
    OUT.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((tail.BASE/"summary.json").read_text())
    cases=[c["case"] for c in baseline["cases"]]
    rows=[]
    for case in cases:
        src,old,ref,cached,op,lo,lv,amap,qvv,t,gamma=components(case)
        selected=[x for x in baseline["paired_lowest_six"] if x["case"]==case]
        indices=[x["ohno_root"]-1 for x in selected]
        x=cached["amplitudes"][indices].reshape(-1,*op.shape)
        transition=np.einsum("pi,ria,qa->rpq",lo,x,lv,optimize=True)
        weights=np.array([amap@(v*v)@amap.T for v in transition])
        jac=-old["exact_exchange"]*q.EV*np.einsum("AB,ABk,rAB->rk",gamma,basis(t)[0],weights)
        for sample,gradient in zip(selected,jac):
            rows.append(dict(case=case,system=old["system"],backend_root=sample["backend_root"],
                baseline_error_ev=sample["ohno_minus_backend_ev"],derivatives_ev=gradient.tolist()))
    molecules=sorted({r["system"] for r in rows})
    fits=dict(global_fit=fit(rows),leave_one_molecule_out={m:fit(rows,m) for m in molecules})
    protocol=dict(centers=CENTERS.tolist(),widths=WIDTHS.tolist(),smoothness=SMOOTHNESS,
        guard_selection_ev=GUARD_SELECTION_EV,guard_floor_ev=GUARD_FLOOR_EV,
        profile_bounds=[.25,1.75],reduced_distance="t=eta_AB*R_AB, eta_AB=(eta_A+eta_B)/2",
        formula="gamma_K=gamma_Ohno*(1+sum_k alpha_k*phi_k(t)); normalized Gaussian radial functions times t^2",
        objective="Equal weight per molecule; excitation differences against backend TDA, plus curvature penalty. Guard existing states with |baseline error|<=0.15 eV.",
        validation="Each LOMO fit excludes both functionals of the withheld molecule; withheld response is rediagonalized without refitting.",
        note="Internal cross-validation on the previously examined corpus, not a new independent external benchmark.",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    q.write_json(OUT/"protocol.json",protocol)
    q.write_json(OUT/"fits.json",fits)
    q.write_json(OUT/"sensitivity.json",dict(rows=rows))
    return cases


def calculate(case):
    q.lib.num_threads(8)
    folder=OUT/"results"/case;folder.mkdir(parents=True,exist_ok=True)
    src,old,ref,cached,base,lo,lv,amap,qvv,t,gamma=components(case)
    backend=np.load(src/"backend_tda.npz")
    fits=json.loads((OUT/"fits.json").read_text())
    record=dict(case=case,system=old["system"],trials=[])
    for label,fit_result in (("global_fit",fits["global_fit"]),
        ("withheld_prediction",fits["leave_one_molecule_out"][old["system"]])):
        q.write_json(folder/"status.json",dict(stage=label,pid=os.getpid()))
        coeff=np.array(fit_result["coefficients"])
        op=tail.variant(base,gamma*(1+basis(t)[0]@coeff),qvv)
        values,x,residuals,gram=tail.solve(op)
        np.savez_compressed(folder/(label+".npz"),energies_hartree=values,amplitudes=x,residuals_hartree=residuals)
        record["trials"].append(dict(label=label,coefficients=coeff.tolist(),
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
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--case",case],
                env=env,stdout=stream,stderr=subprocess.STDOUT)
        return dict(case=case,returncode=result.returncode)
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
        raise SystemExit("Run the numerical tuning on Oracle")
    try:
        calculate(args.case) if args.case else run_all()
    except Exception:
        traceback.print_exc();raise SystemExit(1)
