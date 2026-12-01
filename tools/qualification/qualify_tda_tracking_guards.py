#!/usr/bin/env python3
"""Archived-state cross-basis, ambiguity and covariance diagnostics on Oracle."""
from dataclasses import replace
import json,platform
from qualify_tda_projection_adaptive import q,np,ARCH,OUT,plain,previous
from matrix_gfn2 import ImportedTDAResult,ProjectedTDAVirtualSpace,track_imported_tda_states,TDAStateTrackingPolicy
from matrix_gfn2.tda_virtual_space import _reference_fingerprint


def result(ref,folder):
    ar=np.load(folder/'full_beta_0.5.npz');no=int(sum(ref.occupations>1));vi=np.flatnonzero(ref.occupations<1)
    meta=json.loads((folder/'result.json').read_text());res=next(t for t in meta['trials'] if t['beta']==.5 and t['window']=='full')['residual_max_hartree']
    return ImportedTDAResult(ref.model_id,q.OhnoTDAParameters(.225),q.ImportedTDASelection(1e6),ar['energies_hartree'],ar['amplitudes'],np.repeat(np.flatnonzero(ref.occupations>1),len(vi)),np.tile(vi,no),vi,0,np.full(len(ar['amplitudes']),res),True,'archived-stability-solve',None,None)


def main():
    if not platform.node().startswith('oracle'):raise SystemExit('Run on Oracle')
    q.lib.num_threads(8);_,ref,mol=previous.load('uracil','avdz');a=result(ref,ARCH/'uracil_avdz')
    extra=q.ImportedTDAReference.from_npz(ARCH/'uracil_extra/reference.npz');b=result(extra,ARCH/'uracil_extra')
    emol=q.gto.M(atom=mol.atom,basis=json.loads((ARCH/'uracil_extra/basis.json').read_text()),cart=True,unit='Bohr',verbose=0)
    metric=q.gto.intor_cross('int1e_ovlp',mol,emol)
    default=track_imported_tda_states(ref,a,extra,b,source_state_indices=np.array([7]),cross_overlap_ao=metric)
    explicit=track_imported_tda_states(ref,a,extra,b,source_state_indices=np.array([7]),cross_overlap_ao=metric,policy=TDAStateTrackingPolicy(minimum_overlap=.7,minimum_subspace_overlap=.7))
    try:track_imported_tda_states(ref,a,extra,b)
    except ValueError:missing_metric_rejected=True
    else:raise RuntimeError('Different references accepted without cross metric')
    # A newly present, near-degenerate companion cannot be silently ignored.
    gaps=np.diff(a.excitation_energies_hartree)*q.EV;k=int(np.argmin(gaps));single=replace(a,amplitudes=a.amplitudes[k:k+1],excitation_energies_hartree=a.excitation_energies_hartree[k:k+1],residual_norms_hartree=a.residual_norms_hartree[k:k+1])
    rotation=np.eye(len(a.amplitudes));rotation[k:k+2,k:k+2]=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
    mixed=replace(a,amplitudes=rotation@a.amplitudes)
    boundary=track_imported_tda_states(ref,single,ref,mixed,policy=TDAStateTrackingPolicy(near_degeneracy_ev=float(gaps[k]*1.001+1e-8)))
    if any(g.closed or g.resolved for g in boundary.subspaces) or any(m.individually_resolved for m in boundary.matches):raise RuntimeError('Nonclosed cluster accepted')
    # Re-express the same state vectors in a rotated complete virtual basis.
    nv=len(a.retained_virtual_orbitals);no=int(sum(ref.occupations>1));u=np.linalg.qr(np.random.default_rng(17).normal(size=(nv,nv)))[0]
    space=ProjectedTDAVirtualSpace(_reference_fingerprint(ref),a.retained_virtual_orbitals,u,u.T@(ref.orbital_energies_hartree[a.retained_virtual_orbitals,None]*u),np.ones(nv),nv,nv,np.array([],dtype=int),None)
    rotated=replace(a,selection=None,virtual_space=space,amplitudes=(a.amplitudes.reshape(len(a.amplitudes),no,nv)@u).reshape(a.amplitudes.shape),retained_virtual_orbitals=np.arange(nv),virtual_orbitals=np.tile(np.arange(nv),no))
    covariance=track_imported_tda_states(ref,a,ref,rotated)
    error=max(abs(v-1) for m in covariance.matches for v in (m.amplitude_overlap,m.hole_density_overlap,m.particle_density_overlap,m.nto_spectrum_overlap))
    if error>1e-8:raise RuntimeError('Tracking orbital covariance failed')
    output=dict(complete=True,diffuse_default=plain(default),diffuse_explicit_threshold=plain(explicit),missing_cross_metric_rejected=missing_metric_rejected,nonclosed_cluster=plain(boundary),virtual_rotation_tracking_max_error=float(error),note='Relaxing a diagnostic threshold is explicit and does not alter energies or select a different root; default identity status remains visible.')
    q.write_json(OUT/'tracking_guards.json',output)


if __name__=='__main__':main()
