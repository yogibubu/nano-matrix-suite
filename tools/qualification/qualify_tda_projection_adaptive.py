#!/usr/bin/env python3
"""Oracle comparison: full-space K projection, adaptive windows and subspaces."""
from dataclasses import replace,asdict,is_dataclass
from pathlib import Path
import argparse,hashlib,json,platform
import qualify_tda_extent_stability as previous
from matrix_gfn2 import (ImportedTDAOperator,ProjectedTDAVirtualSpace,
    converge_imported_ohno_tda,track_imported_tda_states,TDAStateTrackingPolicy)
from matrix_gfn2.tda_virtual_space import _reference_fingerprint
q,np=previous.q,previous.np
OUT=q.ROOT/'docs/reports/tda_projection_adaptive_20261022'
ARCH=Path('/example/compute-workspace/MATRIX-runs/tda-extent-stability-20261022-v1/docs/reports/tda_extent_stability_20261022')


def plain(x):
    if is_dataclass(x):return plain(asdict(x))
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def calculate(system):
    q.lib.num_threads(8);dest=OUT/system;dest.mkdir(parents=True,exist_ok=True)
    def stage(s):q.write_json(dest/'status.json',dict(stage=s))
    _,ref,mol=previous.load(system,'avtz');fullwindow=float((ref.orbital_energies_hartree.max()-ref.orbital_energies_hartree[ref.occupations>1].max())*q.EV+1)
    def solve(window,space='full'):
        result=q.imported_ohno_tda(ref,parameters=q.OhnoTDAParameters(.225,extent_filter_space=space),selection=q.ImportedTDASelection(window),roots=24,tolerance_hartree=1e-9,maximum_iterations=2000,maximum_subspace=128)
        if not result.converged:raise RuntimeError('TDA unconverged')
        return result
    stage('full reference');full=solve(fullwindow);opfull=ImportedTDAOperator(ref,parameters=full.parameters,selection=full.selection)
    archived=np.load(ARCH/f'{system}_avtz/full_beta_0.5.npz')
    full_difference=float(np.max(np.abs(full.excitation_energies_hartree-archived['energies_hartree']))*q.EV)
    if full_difference>1e-7:raise RuntimeError('Complete-space model changed')
    record=dict(system=system,full_model_energy_difference_ev=full_difference,full_residual_hartree=float(max(full.residual_norms_hartree)),windows=[])
    for window in (40.,80.):
        stage(f'window {window}');new=solve(window);old=solve(window,'retained');op=ImportedTDAOperator(ref,parameters=new.parameters,selection=new.selection)
        indices=(np.arange(op.shape[0])[:,None]*opfull.shape[1]+(op.virtual-len(op.occupied))).ravel()
        probe=np.random.default_rng(19).normal(size=(op.dimension,3));embedded=np.zeros((opfull.dimension,3));embedded[indices]=probe
        difference=float(np.max(np.abs(op.apply_block(probe)-opfull.apply_block(embedded)[indices])))
        unit=np.zeros((op.dimension,12));positions=np.linspace(0,op.dimension-1,12,dtype=int);unit[positions,np.arange(12)]=1
        diagerr=float(np.max(np.abs(op.apply_block(unit)[positions,np.arange(12)]-op.diagonal_hartree[positions])))
        if max(difference,diagerr)>1e-9:raise RuntimeError('Projection/diagonal mismatch')
        variational=float(np.min(new.excitation_energies_hartree-full.excitation_energies_hartree))*q.EV
        if variational< -1e-7:raise RuntimeError('Galerkin eigenvalue bound failed')
        tracking=track_imported_tda_states(ref,new,ref,full)
        oldmatch=q.assignment(new.amplitudes,old.amplitudes,new.excitation_energies_hartree*q.EV,old.excitation_energies_hartree*q.EV)
        record['windows'].append(dict(window_ev=window,virtuals=op.shape[1],projection_max_error_hartree=difference,diagonal_max_error_hartree=diagerr,min_rank_energy_change_ev=variational,tracking=plain(tracking),new_vs_legacy=oldmatch,energies_ev=(new.excitation_energies_hartree*q.EV).tolist(),full_energies_ev=(full.excitation_energies_hartree*q.EV).tolist(),max_residual_hartree=float(max(new.residual_norms_hartree))))
        q.write_json(dest/'partial.json',record)
    # A genuinely noncanonical subspace must project the entire filtered K.
    stage('noncanonical projection')
    nv=opfull.shape[1];u=np.linalg.qr(np.random.default_rng(37).normal(size=(nv,16)))[0];vi=opfull.virtual
    space=ProjectedTDAVirtualSpace(_reference_fingerprint(ref),vi,u,u.T@(ref.orbital_energies_hartree[vi,None]*u),np.ones(16),16,16,np.array([],dtype=int),None)
    compressed=ImportedTDAOperator(ref,parameters=full.parameters,virtual_space=space)
    z=np.random.default_rng(71).normal(size=(compressed.dimension,2));zfull=np.einsum('iak,ba->ibk',z.reshape(opfull.shape[0],16,2),u).reshape(opfull.dimension,2)
    expected=np.einsum('ibk,ba->iak',opfull.apply_block(zfull).reshape(*opfull.shape,2),u).reshape(compressed.dimension,2)
    err=float(np.max(np.abs(compressed.apply_block(z)-expected)))
    if err>1e-9:raise RuntimeError('Noncanonical Galerkin projection failed')
    record['noncanonical_projection_error_hartree']=err
    stage('adaptive energies and strengths')
    adaptive=converge_imported_ohno_tda(ref,parameters=full.parameters,roots=12,tolerance_hartree=1e-9,maximum_iterations=2000,maximum_subspace=128)
    record['adaptive']=dict(converged=adaptive.converged,reason=adaptive.reason,target_roots=adaptive.target_roots,history=plain(adaptive.history),policy=plain(adaptive.policy))
    if adaptive.candidate_result is not None:
        candidate=adaptive.candidate_result
        track=track_imported_tda_states(ref,candidate,ref,full,source_state_indices=np.array(adaptive.target_roots,dtype=int)-1)
        record['adaptive']['against_full']=plain(track)
        record['adaptive']['full_energy_differences_ev']=[float((candidate.excitation_energies_hartree[m.source_index]-full.excitation_energies_hartree[m.candidate_index])*q.EV) for m in track.matches if m.candidate_index>=0]
        record['adaptive']['full_strength_differences']=[float(candidate.oscillator_strengths[m.source_index]-full.oscillator_strengths[m.candidate_index]) for m in track.matches if m.candidate_index>=0]
    if not adaptive.converged:raise RuntimeError('Adaptive convergence failed; see partial archive')
    stage('adaptive lowest five states')
    compact=converge_imported_ohno_tda(ref,parameters=full.parameters,roots=5,tolerance_hartree=1e-9,maximum_iterations=2000,maximum_subspace=128)
    record['adaptive_five']=dict(converged=compact.converged,reason=compact.reason,target_roots=compact.target_roots,history=plain(compact.history))
    if compact.candidate_result is not None:
        track=track_imported_tda_states(ref,compact.candidate_result,ref,full,source_state_indices=np.array(compact.target_roots,dtype=int)-1)
        record['adaptive_five']['against_full']=plain(track)
        record['adaptive_five']['full_energy_differences_ev']=[float((compact.candidate_result.excitation_energies_hartree[m.source_index]-full.excitation_energies_hartree[m.candidate_index])*q.EV) for m in track.matches if m.candidate_index>=0]
    if not compact.converged:raise RuntimeError('Lowest-five adaptive convergence failed')
    # Rotate the closest real pair to distinguish a resolved span from its roots.
    stage('near-degenerate span continuity')
    gap=np.diff(full.excitation_energies_hartree)*q.EV;k=int(np.argmin(gap));angle=np.pi/4
    u=np.eye(len(full.amplitudes));u[k:k+2,k:k+2]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
    rotated=replace(full,amplitudes=u@full.amplitudes,oscillator_strengths=None,transition_dipoles_au=None)
    tp=TDAStateTrackingPolicy(near_degeneracy_ev=float(gap[k]*1.001+1e-8))
    controlled=track_imported_tda_states(ref,full,ref,rotated,source_state_indices=np.array([k,k+1]),policy=tp)
    if not all(g.resolved for g in controlled.subspaces) or any(m.individually_resolved for m in controlled.matches):raise RuntimeError('Span/root distinction failed')
    record['rotated_near_degenerate_control']=plain(controlled)
    # Cross-basis diffuse state continuations: compare with the archived maps.
    if system=='uracil':
        stage('cross-basis diffuse tracking')
        _,dz,dmol=previous.load(system,'avdz')
        def archived_result(ref,folder):
            arr=np.load(folder/'full_beta_0.5.npz');no=int(sum(ref.occupations>1));vir=np.flatnonzero(ref.occupations<1);n=len(arr['energies_hartree'])
            return replace(full,reference_model_id=ref.model_id,selection=q.ImportedTDASelection(1e6),amplitudes=arr['amplitudes'],excitation_energies_hartree=arr['energies_hartree'],occupied_orbitals=np.repeat(np.flatnonzero(ref.occupations>1),len(vir)),virtual_orbitals=np.tile(vir,no),retained_virtual_orbitals=vir,discarded_virtual_count=0,residual_norms_hartree=np.zeros(n),oscillator_strengths=None,transition_dipoles_au=None)
        dresult=archived_result(dz,ARCH/'uracil_avdz')
        extra=q.ImportedTDAReference.from_npz(ARCH/'uracil_extra/reference.npz');eresult=archived_result(extra,ARCH/'uracil_extra')
        basis=json.loads((ARCH/'uracil_extra/basis.json').read_text());emol=q.gto.M(atom=dmol.atom,basis=basis,cart=True,unit='Bohr',verbose=0)
        cross=q.gto.intor_cross('int1e_ovlp',dmol,emol)
        result=track_imported_tda_states(dz,dresult,extra,eresult,source_state_indices=np.array([7]),cross_overlap_ao=cross,policy=TDAStateTrackingPolicy(minimum_overlap=.7,minimum_subspace_overlap=.7))
        record['diffuse_cross_basis_tracking']=plain(result)
        if result.matches[0].candidate_index!=8:raise RuntimeError('Wrong diffuse continuation')
    record['complete']=True
    record['source_sha256']={str(f.relative_to(q.ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),q.ROOT/'packages/matrix-gfn2/src/matrix_gfn2/imported_tda.py',q.ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_state_tracking.py',q.ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_virtual_convergence.py']}
    q.write_json(dest/'result.json',plain(record));stage('complete')


if __name__=='__main__':
    if not platform.node().startswith('oracle'):raise SystemExit('Run on Oracle')
    p=argparse.ArgumentParser();p.add_argument('--system',required=True);a=p.parse_args();calculate(a.system)
