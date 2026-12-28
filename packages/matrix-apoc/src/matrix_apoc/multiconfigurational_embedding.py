"""Qualified CAS active-space transfer and state matching for fixed embedding.

Gaussian performs every HF/CAS/DFT electronic solve. PySCF supplies only
integrals, AO rotations and CI contractions of already computed states.
"""
import itertools
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,qr,solve_triangular


def ao_context(fchk):
    from .state import electronic_state_from_gaussian_fchk
    from .population import pyscf_molecule_from_electronic_state
    from matrix_gaussian.fchk import _read_fchk_blocks
    state=electronic_state_from_gaussian_fchk(fchk);mol=pyscf_molecule_from_electronic_state(state)
    data=_read_fchk_blocks(fchk);n=int(data['Number of basis functions'])
    native=np.asarray(data['Alpha MO coefficients']).reshape(n,n,order='F')
    transform=np.linalg.solve(native.T,state.mo_coefficients[0].T).T
    permutation=np.argmax(abs(transform),axis=1);remainder=transform.copy();remainder[np.arange(n),permutation]=0
    if len(set(permutation))!=n or np.max(abs(remainder))>1e-7:raise ValueError('unsupported signed AO convention conversion')
    return mol,transform,data


def read_cas_packet(folder,fchk,*,state_count):
    from pyscf import fci
    from matrix_gaussian.multiconfigurational import read_native_cas_state
    mol,transform,data=ao_context(fchk)
    records=[read_native_cas_state(Path(folder)/f'matrix_mc_state_{i:03d}.dat') for i in range(1,state_count+1)]
    first=records[0];strings=fci.cistring.make_strings(range(first['ncas']),first['ne'])
    lookup={int(x):j for j,x in enumerate(first['strings'])};order=[lookup[int(x)] for x in strings]
    ci=[r['ci'][np.ix_(order,order)] for r in records]
    active=transform@first['mo'][:,first['ncore']:first['ncore']+first['ncas']]
    transitions=[sum(fci.direct_spin1.trans_rdm1s(ci[0],x,first['ncas'],(first['ne'],)*2)) for x in ci[1:]]
    density=sum(fci.direct_spin1.make_rdm1s(ci[0],first['ncas'],(first['ne'],)*2))
    return dict(molecule=mol,active=active,transitions=transitions,records=records,
        ground_active_density=density)


def minimal_transition_subspace(ground_density,transitions,*,parent_electrons,
        occupied_count,virtual_count,lone_pair_transition_index=None):
    """Select the declared common departure/arrival space without target energies.

    This is the established compact-CAS rule: natural occupations separate
    occupied and virtual parent subspaces; transition densities select the
    common hole/particle directions. A declared lone-pair transition retains
    its leading departure before selecting the remaining pi directions.
    """
    density=np.asarray(ground_density,float);ts=np.asarray(transitions,float)
    n=len(density);no=parent_electrons//2
    if (density.shape!=(n,n) or ts.ndim!=3 or ts.shape[1:]!=(n,n)
            or not len(ts) or parent_electrons%2 or not 0<occupied_count<=no
            or not 0<virtual_count<=n-no
            or not np.isfinite(density).all() or not np.isfinite(ts).all()):
        raise ValueError('finite parent density, transitions and explicit compact dimensions required')
    values,u=np.linalg.eigh((density+density.T)/2);order=np.argsort(values)[::-1]
    occupied=u[:,order[:no]];virtual=u[:,order[no:]]
    def leading(matrix,space,count):
        eigen,v=np.linalg.eigh(space.T@matrix@space);indices=np.argsort(eigen)[::-1]
        if count and eigen[indices[count-1]]<1e-12:
            raise ValueError('declared departure/arrival space has insufficient transition rank')
        return space@v[:,indices[:count]],eigen[indices].tolist()
    holes=sum(t.T@t for t in ts);particles=sum(t@t.T for t in ts)
    if lone_pair_transition_index is None:
        selected,h=leading(holes,occupied,occupied_count)
    else:
        if not 0<=lone_pair_transition_index<len(ts) or occupied_count<2:
            raise ValueError('one explicit lone-pair transition and additional occupied direction required')
        t=ts[lone_pair_transition_index]
        lp,_=leading(t.T@t,occupied,1)
        complement=occupied-lp@(lp.T@occupied)
        remainder,s,_=np.linalg.svd(complement,full_matrices=False)
        space=remainder[:,s>1e-8]
        pi,h=leading(holes-t.T@t,space,occupied_count-1)
        selected=np.column_stack([lp,pi])
    arrivals,p=leading(particles,virtual,virtual_count)
    rotation=np.column_stack([selected,arrivals])
    error=float(np.max(abs(rotation.T@rotation-np.eye(rotation.shape[1]))))
    if error>1e-8:raise ValueError('compact departure/arrival subspace lost orthogonality')
    return rotation,dict(selection='common transition-density departure/arrival subspaces',
        retained_occupied=occupied_count,retained_virtual=virtual_count,
        parent_natural_occupations=values[order].tolist(),hole_weights=h,particle_weights=p,
        lone_pair_transition_index=lone_pair_transition_index,
        selected_parent_active_vectors=rotation.tolist(),orthogonality_error=error,
        target_energies_used=False,new_electronic_solves=0)


def qualify_cas_td_optical_gauge(packet_folder,native_fchk,native_log,td_fingerprints,
        *,cas_state_ids,expected_td_state_ids,source_root_map=None):
    """Qualify FullDiag/CI and CAS/TD phases using existing wavefunctions only.

    Native GUGA coefficients fix the CI convention, including a dark state's
    sign. AO transition-density overlaps then align the electronic methods.
    No electronic solve or sign inferred from an experimental spectrum occurs.
    """
    import hashlib
    from pyscf import fci
    from matrix_gaussian.multiconfigurational import read_native_cas_state,read_printed_guga_ci
    from matrix_gaussian.td_tracking import (REPRESENTATION,read_td_ao_fingerprints,
                                            follow_td_ao_manifold)
    from .state import StateFingerprint
    from .genealogical_ci import project_ci_onto_singlet_csfs,qualify_printed_guga_phase
    configurations,native_roots=read_printed_guga_ci(native_log)
    mol,transform,data=ao_context(native_fchk)
    coefficients=transform@np.asarray(data['Alpha MO coefficients']).reshape(mol.nao,mol.nao,order='F')
    overlap=mol.intor_symmetric('int1e_ovlp')
    rotated={};phase={};records={};sources=[Path(native_fchk),Path(native_log),Path(td_fingerprints)]
    for root in native_roots:
        k=root['state_id'];path=Path(packet_folder)/f'matrix_mc_state_{k:03d}.dat'
        rec=read_native_cas_state(path);sources.append(path);records[k]=rec
        if abs(root['energy_hartree']-rec['energy_hartree'])>6e-8:
            raise ValueError('native printed and complete CI states have different energies')
        ncore,ncas=rec['ncore'],rec['ncas']
        old=transform@rec['mo'][:,ncore:ncore+ncas]
        new=coefficients[:,ncore:ncore+ncas]
        u,s,vt=np.linalg.svd(old.T@overlap@new)
        if max(abs(s-1))>2e-6:raise ValueError('native and exported active subspaces differ')
        strings=fci.cistring.make_strings(range(ncas),rec['ne'])
        lookup={int(x):j for j,x in enumerate(rec['strings'])}
        order=[lookup[int(x)] for x in strings]
        ci=fci.addons.transform_ci_for_orbital_rotation(rec['ci'][np.ix_(order,order)],
            ncas,(rec['ne'],)*2,u@vt)
        projected=project_ci_onto_singlet_csfs(ci,strings,configurations)
        phase[k]=qualify_printed_guga_phase(projected,configurations,root['indices'],root['coefficients'])
        rotated[k]=ci
    if len(cas_state_ids)!=len(expected_td_state_ids) or 1 not in rotated:
        raise ValueError('explicit matched excited-state list and ground CI required')
    first=records[1];active=coefficients[:,first['ncore']:first['ncore']+first['ncas']]
    references=[]
    for k in cas_state_ids:
        # Gaussian's AO fingerprint is excited-bra/ground-ket. Use that same
        # orientation; real dipoles alone cannot detect a transposed density.
        transition=sum(fci.direct_spin1.trans_rdm1s(rotated[k],rotated[1],
            first['ncas'],(first['ne'],)*2))
        density=active@transition@active.T
        references.append(StateFingerprint(k,density.ravel(),REPRESENTATION,source=str(Path(native_fchk).resolve())))
    candidates=read_td_ao_fingerprints(td_fingerprints,source_root_map=source_root_map)
    selected,matches=follow_td_ao_manifold(references,candidates)
    if [s.state_id for s in selected]!=list(expected_td_state_ids):
        raise ValueError('CAS/TD character match differs from the declared physical states')
    return dict(status='JOINT_CI_OPTICAL_PHASE_QUALIFIED',joint_phase_qualification='PASS',
        cas_state_ids=list(cas_state_ids),td_state_ids=list(expected_td_state_ids),
        native_ci_phases={str(k):phase[k] for k in sorted(phase)},
        CAS_to_TD_density_overlaps=[m.overlap for m in matches],
        native_to_TD_state_phases=[phase[k]['phase']*m.phase for k,m in zip(cas_state_ids,matches)],
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        new_electronic_solves=0,
        phase_evidence='complete CI norm, native printed coefficients and AO transition-density character')


def reference_in_target_frame(reference,target,solute_indices):
    from pyscf import gto
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    old=reference['molecule'].copy();xyz=old.atom_coords();indices=np.asarray(solute_indices,int)
    if len(indices)!=len(xyz) or not np.array_equal(old.atom_charges(),target.atom_charges()[indices]):
        raise ValueError('explicit identical ordered solute atom map required')
    aligned,rotation=mass_eckart_align(xyz,target.atom_coords()[indices],old.atom_mass_list(),return_rotation=True)
    coefficients=gto.ao_rotation_matrix(old,rotation)@reference['active'];old.set_geom_(aligned,unit='Bohr')
    if np.max(abs(coefficients.T@old.intor_symmetric('int1e_ovlp')@coefficients-np.eye(coefficients.shape[1])))>2e-6:
        raise ValueError('AO rotation failed independent metric covariance')
    return old,coefficients


def transport_complete_orbital_reference(source_molecule,coefficients,target_molecule):
    """Rotate a saved complete orbital frame into the final native geometry."""
    from pyscf import gto
    old,rotated=reference_in_target_frame(dict(molecule=source_molecule,active=coefficients),
        target_molecule,range(source_molecule.natm))
    metric=target_molecule.intor_symmetric('int1e_ovlp')
    target=np.linalg.solve(metric,gto.intor_cross('int1e_ovlp',target_molecule,old)@rotated)
    error=float(np.max(abs(target.T@metric@target-np.eye(target.shape[1]))))
    if error>2e-6:raise ValueError('final native orbital frame failed metric covariance')
    return target


def initial_orbitals(overlap,occupied,active,ncore):
    eigen,vectors=np.linalg.eigh(active.T@overlap@active)
    if min(eigen)<1e-8:raise ValueError('projected active space lost rank')
    active=active@vectors@np.diag(1/np.sqrt(eigen))@vectors.T
    rest=occupied-active@(active.T@overlap@occupied)
    values,u=np.linalg.eigh(rest.T@overlap@rest);selected=np.argsort(values)[-ncore:]
    if min(values[selected])<1e-8:raise ValueError('inactive occupied space lost rank')
    core=rest@u[:,selected]/np.sqrt(values[selected])
    chol=cholesky(overlap,lower=True);q,_=qr(chol.T@np.column_stack([core,active]),mode='full')
    initial=solve_triangular(chol.T,q);initial[:,ncore:ncore+active.shape[1]]=active
    residual=float(np.max(abs(initial.T@overlap@initial-np.eye(len(initial)))))
    if residual>1e-7:raise ValueError('initial orbitals are not metric-orthonormal')
    return initial,dict(active_projection_gram_minimum=float(min(eigen)),metric_orthonormality_residual=residual)


def extend_active_subspace(overlap,active,candidates):
    """Append independent orbitals without changing the existing active span."""
    metric=np.asarray(overlap,float);old=np.asarray(active,float);extra=np.asarray(candidates,float)
    if (metric.shape!=(len(old),len(old)) or old.ndim!=2 or extra.ndim!=2
            or extra.shape[0]!=len(old) or not extra.shape[1]
            or not all(np.isfinite(a).all() for a in (metric,old,extra))):
        raise ValueError('common finite AO metric and independent candidate orbitals required')
    eigen,vectors=np.linalg.eigh(old.T@metric@old)
    if min(eigen)<=1e-8:raise ValueError('reference active space lost rank')
    base=old@(vectors/np.sqrt(eigen))@vectors.T
    residual=extra-base@(base.T@metric@extra)
    values,u=np.linalg.eigh(residual.T@metric@residual)
    if min(values)<=1e-8:raise ValueError('added orbitals are not independent of the reference active space')
    added=residual@(u/np.sqrt(values))@u.T
    combined=np.column_stack([base,added]);gram=combined.T@metric@combined
    error=float(np.max(abs(gram-np.eye(len(gram)))))
    if error>1e-7:raise ValueError('extended active subspace failed metric orthogonality')
    return combined,dict(retained_reference_orbitals=old.shape[1],added_orbitals=extra.shape[1],
        added_residual_gram_minimum=float(min(values)),metric_orthonormality_residual=error,
        reference_active_span_preserved=True)


def project_embedded_active_space(reference,target_fchk,*,cas,solute_indices,native_mo_coefficients=None,
        additional_target_mo_indices=()):
    from pyscf import gto
    mol,transform,data=ao_context(target_fchk)
    native=np.asarray(data['Alpha MO coefficients']).reshape(mol.nao,mol.nao,order='F') if native_mo_coefficients is None else np.asarray(native_mo_coefficients)
    occupied=transform@native;overlap=mol.intor_symmetric('int1e_ovlp')
    if np.max(abs(occupied.T@overlap@occupied-np.eye(mol.nao)))>2e-6:raise ValueError('native MO/integral metric mismatch')
    old,active=reference_in_target_frame(reference,mol,solute_indices)
    projected=np.linalg.solve(overlap,gto.intor_cross('int1e_ovlp',mol,old)@active)
    extension=None
    if additional_target_mo_indices:
        indices=np.asarray(additional_target_mo_indices)
        if indices.ndim!=1 or indices.dtype.kind not in 'iu' or len(set(indices.tolist()))!=len(indices) or np.any(indices<0) or np.any(indices>=len(occupied)):
            raise ValueError('distinct explicit zero-based target MO indices required')
        projected,extension=extend_active_subspace(overlap,projected,occupied[:,indices])
    if projected.shape[1]!=cas[1]:raise ValueError('CAS size differs from the frozen reference active space and approved additions')
    initial,report=initial_orbitals(overlap,occupied[:,:mol.nelectron//2],projected,(mol.nelectron-cas[0])//2)
    report.update(new_electronic_solves=0,source='native HF; common solute CAS; signed AO metric projection',
        active_extension=extension,additional_target_mo_indices_zero_based=list(additional_target_mo_indices))
    return np.linalg.solve(transform,initial),report


def match_embedded_cas_states(reference,target,*,solute_indices,minimum_overlap,minimum_margin):
    from pyscf import gto
    old,active=reference_in_target_frame(reference,target['molecule'],solute_indices)
    cross=active.T@gto.intor_cross('int1e_ovlp',old,target['molecule'])@target['active']
    n=len(reference['transitions'])
    if len(target['transitions'])!=n:raise ValueError('matching finite CAS state manifolds required')
    scores=np.empty((n,n))
    for i,a in enumerate(reference['transitions']):
        for j,b in enumerate(target['transitions']):
            transformed=cross@b@cross.T
            scores[i,j]=abs(np.vdot(a,transformed))/np.sqrt(np.vdot(a,a).real*np.vdot(b,b).real)
    order=max(itertools.permutations(range(n)),key=lambda p:sum(scores[i,j] for i,j in enumerate(p)))
    margins=[float(scores[i,j]-max([scores[i,k] for k in range(n) if k!=j],default=0.)) for i,j in enumerate(order)]
    return order,dict(scores=scores.tolist(),margins=margins,
        accepted=all(scores[i,j]>=minimum_overlap and margins[i]>=minimum_margin for i,j in enumerate(order)))


def order_reference_transitions(reference,qualified_result,labels):
    """Recover root labels already qualified upstream, without a new assignment."""
    energies=np.array(qualified_result['total_energies_hartree'])
    values=(energies[1:]-energies[0])*27.211386245988
    indices=[]
    for label in labels:
        candidates=np.flatnonzero(abs(values-qualified_result['excitation_energies_ev'][label])<1e-8)
        if len(candidates)!=1:raise ValueError('qualified reference root label is not uniquely recoverable')
        indices.append(int(candidates[0]))
    if len(set(indices))!=len(indices):raise ValueError('qualified reference root labels overlap')
    result=dict(reference);result['transitions']=[reference['transitions'][i] for i in indices]
    return result


def match_extended_reference_states(reference,target,*,solute_indices,reference_labels,
        orbital_reference_coefficients,additional_transitions,minimum_overlap,minimum_margin):
    """Assign a larger computed manifold against retained CAS and added MO states.

    All reference densities are expressed in the target AO frame. Added
    one-electron references identify character; they do not supply energies,
    optimize a wavefunction or fix the assignment by root number.
    """
    from pyscf import gto
    from . import ExcitedState,match_excited_states
    mol=target['molecule'];overlap=mol.intor_symmetric('int1e_ovlp')
    old,active=reference_in_target_frame(reference,mol,solute_indices)
    projected=np.linalg.solve(overlap,gto.intor_cross('int1e_ovlp',mol,old)@active)
    labels=list(reference_labels)
    if len(labels)!=len(reference['transitions']):raise ValueError('one explicit label per retained CAS transition required')
    densities=[projected@t@projected.T for t in reference['transitions']]
    orbitals=np.asarray(orbital_reference_coefficients,float)
    if orbitals.ndim!=2 or len(orbitals)!=len(overlap):raise ValueError('target-frame reference orbital coefficients required')
    for spec in additional_transitions:
        occupied,virtual=spec['occupied_mo_index_zero_based'],spec['virtual_mo_index_zero_based']
        if occupied==virtual or min(occupied,virtual)<0 or max(occupied,virtual)>=orbitals.shape[1]:
            raise ValueError('distinct valid occupied/virtual reference indices required')
        densities.append(np.outer(orbitals[:,virtual],orbitals[:,occupied]));labels.append(spec['label'])
    if len(labels)!=len(set(labels)) or len(labels)>len(target['transitions']):raise ValueError('distinct references cannot exceed the computed excited manifold')
    a=target['active'];targets=[a@t@a.T for t in target['transitions']]
    matches=match_excited_states(tuple(ExcitedState(i+1,t) for i,t in enumerate(densities)),
        tuple(ExcitedState(i+1,t) for i,t in enumerate(targets)),overlap,
        overlap_reference=overlap,overlap_candidate=overlap,
        minimum_overlap=minimum_overlap,ambiguity_margin=minimum_margin)
    return dict(accepted=all(m.continuous and not m.ambiguous for m in matches),
        native_root_by_label={label:int(m.candidate_state_id+1) for label,m in zip(labels,matches)},
        overlaps={label:float(m.overlap) for label,m in zip(labels,matches)},
        margins={label:float(m.margin) for label,m in zip(labels,matches)},
        additional_references_supply_character_only=True,
        unassigned_native_roots=sorted(set(range(2,len(targets)+2))
            -{int(m.candidate_state_id+1) for m in matches}),new_electronic_solves=0)
