#!/usr/bin/env python3
"""Fixed-parameter uracil application: new references, virtual convergence, std2.

Run quantum calculations only on Oracle. No production source is changed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,os,platform,subprocess,sys,traceback
from pathlib import Path
import qualify_tda_jk_references as r

q,np=r.q,r.np
OUT=q.ROOT/"docs/reports/tda_uracil_application_20261022"


def rectangle(result,nmo,no):
    return q.expanded(result,nmo).reshape(len(result.amplitudes),nmo,nmo)[:,:no,no:].reshape(len(result.amplitudes),-1)


def calculate(method,basis):
    q.lib.num_threads(8)
    protocol=json.loads((OUT/"protocol.json").read_text());name=method.lower()+("_avtz" if basis.endswith("VTZ") else "_avdz")
    folder=OUT/"results"/name;folder.mkdir(parents=True,exist_ok=True)
    def stage(label):q.write_json(folder/"status.json",dict(stage=label,pid=os.getpid()))
    stage("ground-state SCF")
    lines=(OUT/"inputs/uracil.xyz").read_text().splitlines()
    mol=q.gto.M(atom="\n".join(lines[2:]),basis=basis,cart=True,unit="Angstrom",verbose=4,
        output=str(folder/"backend.log"),max_memory=120000)
    r.scf.hf.overlap_zero_eigenvalue_threshold=1e-10
    mf=q.dft.RKS(mol);mf.xc=method;mf.grids.level=3
    mf.conv_tol=1e-10;mf.conv_tol_grad=3e-8;mf.max_cycle=200;mf.chkfile=str(folder/"backend.chk")
    if (folder/"backend.chk").exists():mf.init_guess="chkfile"
    mf.kernel();newton_retry=not mf.converged
    if newton_retry:mf=mf.newton();mf.max_cycle=100;mf.kernel()
    if not mf.converged:raise RuntimeError("SCF did not converge")
    s,f=mf.get_ovlp(),mf.get_fock();dm=mf.make_rdm1()
    mf.mo_energy,mf.mo_coeff=mf.eig(f,s);mf.mo_occ=mf.get_occ(mf.mo_energy,mf.mo_coeff)
    se,su=np.linalg.eigh(s);ss=(su*np.sqrt(np.maximum(se,0)))@su.T
    density_change=float(np.max(np.abs(ss@(mf.make_rdm1()-dm)@ss)))
    if density_change>1e-6:raise RuntimeError("Canonicalization changed physical density")
    ao_atom=np.empty(mol.nao_nr(),int)
    for a,(_,_,start,stop) in enumerate(mol.aoslice_by_atom()):ao_atom[start:stop]=a
    np.savez_compressed(folder/"reference.npz",model_id=f"QUEST/uracil/{method}/{basis}/cart",
        atomic_numbers=mol.atom_charges(),coordinates_bohr=mol.atom_coords(),ao_atom=ao_atom,overlap=s,fock=f,
        coefficients=mf.mo_coeff,orbital_energies_hartree=mf.mo_energy,occupations=mf.mo_occ,
        dipole_ao=-mol.intor("int1e_r",comp=3))
    ref=q.ImportedTDAReference.from_npz(folder/"reference.npz")
    ax=float(mf._numint.rsh_and_hybrid_coeff(mf.xc,spin=0)[2])
    parameters=q.OhnoTDAParameters.from_ground_state_exchange(ax, extent_exchange_damping=0)
    no=int(sum(mf.mo_occ>1));nmo=len(mf.mo_energy)
    full_window=float((mf.mo_energy.max()-mf.mo_energy[mf.mo_occ>1].max())*q.EV+1)
    def solve(params,window):
        result=q.imported_ohno_tda(ref,parameters=params,selection=q.ImportedTDASelection(window),
            roots=protocol["roots"],tolerance_hartree=protocol["eigen_residual_hartree"],maximum_iterations=2000,maximum_subspace=128)
        if not result.converged:raise RuntimeError("TDA response did not converge")
        return result
    stage("selected full-space response")
    selected=solve(parameters,full_window)
    if selected.discarded_virtual_count:raise RuntimeError("Full space truncated")
    x=selected.amplitudes
    assignments,descriptors,symmetry=r.assign_targets(mol,ref,x,protocol["targets"])
    np.savez_compressed(folder/"selected_full.npz",amplitudes=x,energies_hartree=selected.excitation_energies_hartree,
        oscillator_strengths=selected.oscillator_strengths)
    record=dict(case=name,method=method,basis=basis,ground_exchange=ax,response_exchange=parameters.exact_exchange,
        scf_converged=mf.converged,newton_retry=newton_retry,scf_energy_hartree=mf.e_tot,
        metric_density_change_on_canonicalization=density_change,nao=mol.nao_nr(),nmo=nmo,
        selected=q.response_record(selected),assignments=assignments,descriptors=descriptors,symmetry=symmetry,
        original=None,windows=[],std2=[],full_window_ev=full_window)
    q.write_json(folder/"partial.json",record)
    stage("original full-space response")
    original=solve(q.OhnoTDAParameters(ax, extent_exchange_damping=0),full_window)
    record["original"]=dict(**q.response_record(original),matched_to_selected=q.assignment(original.amplitudes,x,
        original.excitation_energies_hartree*q.EV,selected.excitation_energies_hartree*q.EV))
    np.savez_compressed(folder/"original_full.npz",amplitudes=original.amplitudes,
        energies_hartree=original.excitation_energies_hartree,oscillator_strengths=original.oscillator_strengths)
    for window in protocol["windows_ev"]:
        stage(f"virtual window {window:g} eV")
        trial=solve(parameters,window);vectors=rectangle(trial,nmo,no)
        record["windows"].append(dict(window_ev=window,**q.response_record(trial),
            matched_to_selected=q.assignment(vectors,x,trial.excitation_energies_hartree*q.EV,selected.excitation_energies_hartree*q.EV)))
        q.write_json(folder/"partial.json",record)
    for cutoff in (15,20):
        stage(f"std2 {cutoff} eV")
        std,energies,vectors=q.std2_run(mf,folder/f"std2_{cutoff}",Path("/example/compute-workspace/.local/bin/std2"),ax,cutoff,
            x,selected.excitation_energies_hartree)
        std["matched_to_selected"]=std.pop("matched_to_backend")
        mu=np.einsum("mi,dmn,na->dia",ref.coefficients[:,:no],ref.dipole_ao,ref.coefficients[:,no:]).reshape(3,-1)
        moments=np.sqrt(2)*vectors@mu.T
        std["common_ao_oscillator_strengths"]=((2/3)*np.maximum(energies,0)*np.sum(moments*moments,axis=1)).tolist()
        record["std2"].append(std);q.write_json(folder/"partial.json",record)
    record["reference_sha256"]=hashlib.sha256((folder/"reference.npz").read_bytes()).hexdigest()
    q.write_json(folder/"result.json",record);stage("complete")


def run_all():
    protocol=json.loads((OUT/"protocol.json").read_text());state=dict(cases=[])
    def worker(case):
        name=case["method"].lower()+("_avtz" if case["basis"].endswith("VTZ") else "_avdz")
        folder=OUT/"results"/name;folder.mkdir(parents=True,exist_ok=True)
        with (folder/"worker.log").open("w") as log:
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--method",case["method"],"--basis",case["basis"]],
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="8",MKL_NUM_THREADS="8"))
        return dict(case=name,returncode=proc.returncode)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for job in as_completed([pool.submit(worker,c) for c in protocol["cases"]]):
            state["cases"].append(job.result());q.write_json(OUT/"status.json",state)
    state["complete"]=all(c["returncode"]==0 for c in state["cases"]);q.write_json(OUT/"status.json",state)


if __name__=="__main__":
    if not platform.node().startswith("oracle"):raise SystemExit("Run the application calculations on Oracle")
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--method");parser.add_argument("--basis",default="aug-cc-pVDZ");a=parser.parse_args()
    try:calculate(a.method,a.basis) if a.method else run_all()
    except Exception:traceback.print_exc();raise SystemExit(1)
