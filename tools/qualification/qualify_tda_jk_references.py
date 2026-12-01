#!/usr/bin/env python3
"""Frozen QUEST references and conservative symmetry/character assignments.

New SCF calculations run on Oracle. This script does not build backend TDA
ERIs: the independent physical targets are the frozen QUEST TBE records.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import traceback

import qualify_independent_dft_tda as q
from pyscf import scf,symm

np=q.np
REPORT=q.ROOT/"docs/reports/tda_jk_finalization_20261022"
TRAIN=Path("/example/compute-workspace/MATRIX-runs/tda-dft-independent-20261022-v1/docs/reports/independent_dft_tda_20261022")


def symmetry_states(mol,reference,vectors):
    sm=q.gto.M(atom=mol.atom,basis=mol.basis,cart=True,unit=mol.unit,symmetry=True,verbose=0)
    s,c=reference.overlap,reference.coefficients
    weights=[]
    for b in sm.symm_orb:
        z=b.T@s@c;weights.append(np.einsum("ip,ip->p",z,np.linalg.solve(b.T@s@b,z)))
    weights=np.array(weights);idx=weights.argmax(axis=0)
    ids=np.array(sm.irrep_id)[idx];purity=weights[idx,np.arange(len(idx))]
    no=int(np.count_nonzero(reference.occupations>1))
    products=ids[:no,None]^ids[None,no:]
    pair_purity=purity[:no,None]*purity[None,no:]
    records=[]
    for x in vectors.reshape(-1,no,c.shape[1]-no):
        p=x*x;fractions={symm.irrep_id2name(sm.groupname,int(i)):float(p[products==i].sum()) for i in np.unique(products)}
        label=max(fractions,key=fractions.get)
        records.append(dict(irrep=label,irrep_weight=fractions[label],
            orbital_purity=float(np.sum(p*pair_purity)),reliable=bool(fractions[label]>.98 and np.sum(p*pair_purity)>.98)))
    return records


def canonical_label(label):
    return label.replace('"',"''").replace("_","").replace(" ","")


def assign_targets(mol,reference,vectors,targets):
    descriptors=q.descriptors(mol,reference,vectors)
    labels=symmetry_states(mol,reference,vectors)
    z=reference.atomic_numbers
    oxy=np.flatnonzero(z==8);nitro=[]
    if len(oxy)==2 and np.any(z==7):
        n=min(np.flatnonzero(z==7),key=lambda n:np.linalg.norm(reference.coordinates_bohr[oxy]-reference.coordinates_bohr[n],axis=1).sum())
        nitro=[int(n),*map(int,oxy)]
    out=[]
    for target in targets:
        desired=canonical_label(re.sub(r"\^1","",target["state"]))
        eligible=[]
        for root,(d,s) in enumerate(zip(descriptors,labels),1):
            actual=canonical_label(s["irrep"])
            compatible=actual==desired or actual in ("B1","B2") and desired in ("B1","B2")
            if not compatible or not s["reliable"]:
                continue
            ratio=d["particle_variance_bohr2"]/max(d["hole_variance_bohr2"],1e-12)
            hp,pp=d.get("hole_parity",0),d.get("particle_parity",0)
            family=target["family"]
            if family=="npi":good=hp>.8 and pp<-.8 and ratio<3
            elif family=="ppi":good=hp<-.8 and ratio<3
            elif family=="rydberg":
                good=ratio>=3
                if target["type"].startswith("n3"):good=good and hp>.8
                elif target["type"].startswith("p3"):good=good and hp<-.8
            elif family=="ct":
                gain=sum(d["particle_atom_populations"][i]-d["hole_atom_populations"][i] for i in nitro)
                good=bool(nitro) and gain>=.2 and ratio<3 and hp<-.8
            else:good=False
            if good:eligible.append(root)
        ordinal=target.get("ordinal_in_family",1)
        root=eligible[ordinal-1] if len(eligible)>=ordinal else None
        out.append(dict(**target,reference_root=root,eligible_roots=eligible,
            resolved=root is not None,descriptor=descriptors[root-1] if root else None,
            symmetry=labels[root-1] if root else None))
    return out,descriptors,labels


def calculate(system,method,basis):
    q.lib.num_threads(8)
    protocol=json.loads((REPORT/"protocol.json").read_text())
    case=next(c for c in protocol["holdout"] if c["system"]==system)
    name=system+"_"+method.lower()+("_avtz" if basis!="aug-cc-pVDZ" else "")
    folder=REPORT/"holdout"/name;folder.mkdir(parents=True,exist_ok=True)
    def stage(label):q.write_json(folder/"status.json",dict(stage=label,pid=os.getpid()))
    stage("SCF")
    xyz=(REPORT/"inputs"/case["geometry"]).read_text().splitlines()
    mol=q.gto.M(atom="\n".join(xyz[2:]),basis=basis,cart=True,unit="Angstrom",
        verbose=4,output=str(folder/"backend.log"),max_memory=60000)
    scf.hf.overlap_zero_eigenvalue_threshold=1e-10
    mf=q.dft.RKS(mol);mf.xc=method;mf.grids.level=3
    mf.conv_tol=1e-12;mf.conv_tol_grad=1e-8;mf.max_cycle=200;mf.chkfile=str(folder/"backend.chk")
    mf.kernel()
    newton_retry=not mf.converged
    if newton_retry:
        mf=mf.newton();mf.max_cycle=100;mf.kernel()
    if not mf.converged:
        # Diffuse sulfur AO densities can reach an energy noise floor before
        # 1e-12 Ha. Keep a strict orbital gradient and record this retry.
        mf.conv_tol=1e-10;mf.conv_tol_grad=3e-8;mf.max_cycle=100;mf.kernel()
    if not mf.converged:raise RuntimeError("Ground state did not converge")
    s=mf.get_ovlp();f=mf.get_fock();old_density=mf.make_rdm1()
    # Export the actual final Fock and its full canonical eigenvectors together.
    mf.mo_energy,mf.mo_coeff=mf.eig(f,s)
    mf.mo_occ=mf.get_occ(mf.mo_energy,mf.mo_coeff)
    density_change=float(np.max(np.abs(mf.make_rdm1()-old_density)))
    se,su=np.linalg.eigh(s);ss=(su*np.sqrt(np.maximum(se,0)))@su.T
    metric_density_change=float(np.max(np.abs(ss@(mf.make_rdm1()-old_density)@ss)))
    # Raw AO density coefficients amplify tiny errors in a diffuse basis.
    # Compare the physical density in the orthonormal metric instead.
    if metric_density_change>1e-6:raise RuntimeError("Final Fock canonicalization changed the occupied density")
    ao_atom=np.empty(mol.nao_nr(),dtype=int)
    for atom,(_,_,start,stop) in enumerate(mol.aoslice_by_atom()):ao_atom[start:stop]=atom
    np.savez_compressed(folder/"reference.npz",model_id=f"QUEST/{system}/{method}/{basis}/cart",
        atomic_numbers=mol.atom_charges(),coordinates_bohr=mol.atom_coords(),ao_atom=ao_atom,
        overlap=s,fock=f,coefficients=mf.mo_coeff,orbital_energies_hartree=mf.mo_energy,
        occupations=mf.mo_occ,dipole_ao=-mol.intor("int1e_r",comp=3))
    reference=q.ImportedTDAReference.from_npz(folder/"reference.npz")
    stage("Full-space baseline TDA")
    ax=float(mf._numint.rsh_and_hybrid_coeff(mf.xc,spin=0)[2])
    window=float((mf.mo_energy.max()-mf.mo_energy[mf.mo_occ>1].max())*q.EV+1)
    baseline=q.imported_ohno_tda(reference,parameters=q.OhnoTDAParameters(ax, extent_exchange_damping=0),
        selection=q.ImportedTDASelection(window),roots=32,tolerance_hartree=1e-9,
        maximum_iterations=2000,maximum_subspace=160)
    if not baseline.converged or baseline.discarded_virtual_count:raise RuntimeError("Baseline response failed")
    x=baseline.amplitudes
    np.savez_compressed(folder/"baseline.npz",amplitudes=x,energies_hartree=baseline.excitation_energies_hartree,
        oscillator_strengths=baseline.oscillator_strengths)
    assignments,descriptors,labels=assign_targets(mol,reference,x,case["targets"])
    record=dict(case=name,system=system,method=method,basis=basis,exact_exchange=ax,
        density_change_on_canonicalization=density_change,scf_converged=True,
        metric_density_change_on_canonicalization=metric_density_change,
        scf_newton_retry=newton_retry,
        scf_energy_tolerance_hartree=mf.conv_tol,scf_gradient_tolerance=mf.conv_tol_grad,
        residuals_hartree=baseline.residual_norms_hartree.tolist(),
        roots_ev=(baseline.excitation_energies_hartree*q.EV).tolist(),assignments=assignments,
        descriptors=descriptors,symmetry=labels,std2=[])
    q.write_json(folder/"partial.json",record)
    if basis=="aug-cc-pVDZ":
        stage("std2 comparison")
        previous=None
        for cutoff in (15,20):
            std,se,sx=q.std2_run(mf,folder/f"std2_{cutoff}",Path("/example/compute-workspace/.local/bin/std2"),
                ax,cutoff,x,baseline.excitation_energies_hartree)
            std["matched_to_baseline"]=std.pop("matched_to_backend")
            if previous is not None:std["previous_cutoff_to_current"]=q.assignment(previous[1],sx,previous[0]*q.EV,se*q.EV)
            previous=se,sx;record["std2"].append(std);q.write_json(folder/"partial.json",record)
    q.write_json(folder/"result.json",record);stage("complete")


def run_all():
    p=json.loads((REPORT/"protocol.json").read_text())
    tasks=[(c["system"],m,"aug-cc-pVDZ") for c in p["holdout"] for m in p["methods"]]
    tasks.extend((c["system"],c["method"],c["basis"]) for c in p["basis_checks"])
    def run(task):
        system,method,basis=task
        name=system+"_"+method.lower()+("_avtz" if basis!="aug-cc-pVDZ" else "")
        folder=REPORT/"holdout"/name;folder.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="8",MKL_NUM_THREADS="8")
        with (folder/"worker.log").open("w") as log:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--system",system,
                "--method",method,"--basis",basis],env=env,stdout=log,stderr=subprocess.STDOUT)
        return dict(case=name,returncode=result.returncode)
    state=dict(cases=[])
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run,t) for t in tasks]
        for job in as_completed(jobs):state["cases"].append(job.result());q.write_json(REPORT/"reference_status.json",state)
    state["complete"]=all(c["returncode"]==0 for c in state["cases"])
    q.write_json(REPORT/"reference_status.json",state)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--system")
    parser.add_argument("--method",default="B3LYP");parser.add_argument("--basis",default="aug-cc-pVDZ")
    args=parser.parse_args()
    if not platform.node().startswith("oracle"):raise SystemExit("Run SCF and validation on Oracle")
    try:calculate(args.system,args.method,args.basis) if args.system else run_all()
    except Exception:traceback.print_exc();raise SystemExit(1)
