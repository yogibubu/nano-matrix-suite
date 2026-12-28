"""MO-invariant Gaussian TD fingerprints in their checkpoint AO convention.

Printed amplitudes remain thresholded diagnostic data. Transforming them with
that point's orbitals removes spurious changes caused by MO signs and labels.
Checkpoint frames are aligned with their AO rotations before comparison.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

REPRESENTATION = 'gaussian-td-transition-density-ao-v1'


def read_td_ao_fingerprints(path,*,ground_energy_hartree=0.,source_root_map=None,
        native_checkpoint_energies=False):
    """Read an identified native manifold for the standard APOC matcher."""
    from matrix_apoc import StateFingerprint
    with np.load(path,allow_pickle=False) as data:
        ids=np.asarray(data['state_ids'],int);energies=np.asarray(data['excitation_energies_hartree'],float)
        vectors=np.asarray(data['vectors'],float);representation=str(np.asarray(data['representation']).ravel()[0])
        source=str(np.asarray(data['state_source_file']).ravel()[0])
    matches=[]
    for old,new in (source_root_map or {}).items():
        try:relative=Path(source).relative_to(old)
        except ValueError:continue
        matches.append(str(Path(new)/relative))
    if len(matches)>1:raise ValueError('ambiguous relocated Gaussian source root')
    if matches:source=matches[0]
    if representation!=REPRESENTATION or vectors.shape[0]!=len(ids) or energies.shape!=ids.shape:
        raise ValueError('complete native AO transition-density manifold required')
    if native_checkpoint_energies:
        energies=read_native_td_excitation_energies(source,ids)
    return tuple(StateFingerprint(int(i),v,representation,energy_hartree=float(ground_energy_hartree+e),source=source)
        for i,e,v in zip(ids,energies,vectors))


def read_native_td_excitation_energies(source,state_ids):
    """Use native ETran energies, rather than four-decimal eV log labels.

    The ETran records contain absolute state energies. Subtract the SCF energy
    at the same geometry, never Total Energy (which is the selected excited
    state). Tracking vectors and state identities are unchanged.
    """
    from .fchk import _read_fchk_blocks
    blocks=_read_fchk_blocks(source)
    scalars=np.asarray(blocks['ETran scalars'],int)
    ids=np.asarray(state_ids)
    values=np.asarray(blocks['ETran state values'],float)
    count=int(scalars[0]);ground=float(blocks['SCF Energy'])
    if (count<1 or ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids<1)
            or np.any(ids>count) or len(values)<16*count or not np.isfinite(ground)):
        raise ValueError('native ETran state identities and same-geometry SCF energy required')
    energies=values[:16*count].reshape(count,16)[:,0]-ground
    if not np.isfinite(energies).all() or np.any(energies<=0):
        raise ValueError('positive native excitation energies required')
    return energies[ids-1]


def follow_td_ao_manifold(reference_states,candidates,*,minimum_overlap=.70,ambiguity_margin=.05):
    """Match a whole manifold with one AO rotation/cross-overlap evaluation."""
    from matrix_apoc import ExcitedState,match_excited_states,StateContinuityError
    references=tuple(reference_states);candidates=tuple(candidates)
    if (not references or not candidates or any(x.representation!=REPRESENTATION for x in references+candidates)
            or len({x.source for x in references})!=1 or len({x.source for x in candidates})!=1):
        raise ValueError('one identified Gaussian AO source per manifold required')
    sl,sr,cross,ao=_aligned_ao_pair(references[0].source,candidates[0].source)
    def convert(item,dimension,transform=None):
        density=item.vector.reshape(dimension,dimension)
        if transform is not None:density=transform@density@transform.T
        return ExcitedState(item.state_id,density,energy_hartree=item.energy_hartree)
    matches=match_excited_states(tuple(convert(x,len(sl)) for x in references),
        tuple(convert(x,len(sr),ao) for x in candidates),cross,overlap_reference=sl,overlap_candidate=sr,
        minimum_overlap=minimum_overlap,ambiguity_margin=ambiguity_margin)
    if len(matches)!=len(references) or any(not x.continuous or x.ambiguous for x in matches):
        raise StateContinuityError('native manifold continuation is ambiguous or has insufficient overlap')
    selected=tuple(next(x for x in candidates if x.state_id==match.candidate_state_id) for match in matches)
    return selected,matches


@lru_cache(maxsize=24)
def _wavefunction(source):
    from types import SimpleNamespace
    from matrix_apoc.state import electronic_state_from_gaussian_fchk
    from matrix_apoc.population import pyscf_molecule_from_electronic_state

    state = electronic_state_from_gaussian_fchk(source)
    if len(state.mo_coefficients) != 1:
        raise ValueError('Gaussian AO TD tracking requires a restricted checkpoint')
    molecule = pyscf_molecule_from_electronic_state(state)
    overlap = molecule.intor_symmetric('int1e_ovlp')
    coefficients = state.mo_coefficients[0]
    if not np.allclose(coefficients.T @ overlap @ coefficients,
                       np.eye(coefficients.shape[1]), atol=2e-6, rtol=0.):
        raise ValueError('Gaussian tracking checkpoint orbitals are not AO-metric orthonormal')
    data = SimpleNamespace(atnums=state.atomic_numbers, atcoords=state.coordinates_bohr,
                           mo=SimpleNamespace(coeffsa=coefficients), molecule=molecule,electronic_state=state)
    return data, overlap


def _aligned_ao_pair(reference_source,candidate_source):
    from pyscf import gto
    from matrix_apoc import reorient_electronic_state
    left,sl=_wavefunction(reference_source);right,_=_wavefunction(candidate_source)
    if not np.array_equal(left.atnums,right.atnums):raise ValueError('identical ordered atoms required')
    lc,rc=left.atcoords.mean(axis=0),right.atcoords.mean(axis=0)
    u,_,vt=np.linalg.svd((right.atcoords-rc).T@(left.atcoords-lc))
    rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    target=(right.atcoords-rc)@rotation+lc
    try:
        moved,alignment=reorient_electronic_state(right.electronic_state,target)
        ao=right.molecule.ao_rotation_matrix(alignment.rotation)
    except ValueError as error:
        if 'AO rotation does not preserve' not in str(error):raise
        # Native Euler-angle clipping can lose a tiny angle near an axis.
        # Factor the SAME rigid rotation into two nonsingular rotations;
        # both factors must pass the unchanged APOC overlap-metric gate.
        from scipy.spatial.transform import Rotation
        from matrix_apoc.population import pyscf_molecule_from_electronic_state
        intermediate_rotation=Rotation.from_rotvec([.37,.23,-.41]).as_matrix()
        intermediate,_=reorient_electronic_state(right.electronic_state,
            (right.atcoords-rc)@intermediate_rotation+rc)
        first=right.molecule.ao_rotation_matrix(intermediate_rotation)
        moved,alignment=reorient_electronic_state(intermediate,target)
        intermediate_molecule=pyscf_molecule_from_electronic_state(intermediate)
        ao=intermediate_molecule.ao_rotation_matrix(alignment.rotation)@first
    if not np.allclose(ao.T@moved.overlap_ao@ao,right.molecule.intor_symmetric('int1e_ovlp'),atol=2e-7,rtol=0):
        raise ValueError('composed AO rotation does not preserve the electronic overlap metric')
    # APOC uses the row-vector geometry rotation itself, not its inverse.
    # Its frame owner independently qualifies the complete AO overlap metric.
    molecule=right.molecule.copy();molecule.set_geom_(moved.coordinates_bohr,unit='Bohr')
    cross=gto.intor_cross('int1e_ovlp',left.molecule,molecule)
    return sl,moved.overlap_ao,cross,ao


def write_td_ao_fingerprints(log_path, fchk_path, output):
    from .electronic import gaussian_state_fingerprint_data

    state_data = gaussian_state_fingerprint_data(log_path)
    if state_data is None:
        raise ValueError('Gaussian log contains no TD amplitudes for AO tracking')
    ids, energies, vectors, representation = state_data
    if representation != 'gaussian-td-configurations-v1':
        raise ValueError('Gaussian AO TD tracking does not interpret EOM amplitudes')
    # GDV adds a response label (e.g. TDA-FC) to the FCHK method field.
    # IOData expects three tokens. Preserve all numeric/basis/orbital records
    # and the original checkpoint; normalize only this separate import copy.
    source = Path(fchk_path)
    lines = source.read_text().splitlines(keepends=True)
    header = lines[1].split()
    if len(header) > 3:
        lines[1] = f'{header[0]:10s}{header[1]:60s}{header[-1]}\n'
    imported = Path(output).with_name('gaussian_tracking.fchk').resolve()
    imported.write_text(''.join(lines))
    _wavefunction.cache_clear()
    data, _ = _wavefunction(str(imported))
    C = data.mo.coeffsa
    dimension = int(round(np.sqrt(vectors.shape[1])))
    if dimension * dimension != vectors.shape[1]:
        raise ValueError('Gaussian configuration fingerprint is not a square orbital array')
    densities = []
    for vector in vectors:
        amplitudes = vector.reshape(dimension, dimension)
        occupied, virtual = np.nonzero(amplitudes)
        if (np.any(occupied < 1) or np.any(virtual < 1)
                or np.any(occupied > C.shape[1]) or np.any(virtual > C.shape[1])):
            raise ValueError('Gaussian printed orbital index is outside the checkpoint MO space')
        # The log parser deliberately retains Gaussian's ONE-based indices.
        density = (C[:, occupied - 1] * amplitudes[occupied, virtual]) @ C[:, virtual - 1].T
        densities.append(density.ravel())
    target = Path(output)
    np.savez_compressed(target, state_ids=ids, excitation_energies_hartree=energies,
                        vectors=np.asarray(densities), representation=np.asarray([REPRESENTATION]),
                        state_source_file=np.asarray([str(imported)]))
    return target


def follow_td_ao_fingerprint(reference, candidates, **criteria):
    from matrix_apoc import ExcitedState, follow_excited_state

    candidates = tuple(candidates)
    if not candidates or any(item.representation != REPRESENTATION for item in candidates):
        raise ValueError('Gaussian AO tracking requires a consistent candidate representation')
    sources = {str(item.source) for item in candidates}
    if len(sources) != 1 or not reference.source:
        raise ValueError('Gaussian AO tracking requires one checkpoint per manifold')
    Sl,Sr,cross,ao_rotation=_aligned_ao_pair(str(reference.source),sources.pop())
    def state(item, size, transform=None):
        density = item.vector.reshape(size, size)
        if transform is not None:
            density = transform @ density @ transform.T
        return ExcitedState(item.state_id, density,
                            energy_hartree=item.energy_hartree, label=item.label)
    selected, match = follow_excited_state(state(reference, len(Sl)),
        tuple(state(item, len(Sr), ao_rotation) for item in candidates), cross,
        overlap_reference=Sl, overlap_candidate=Sr, **criteria)
    return next(item for item in candidates if item.state_id == selected.state_id), match


def phase_of_followed_td_endpoint(reference, candidate, *, path_qualification):
    """Phase of an already followed adiabatic endpoint, not a new assignment.

    Electronic character can rotate substantially between distant geometries.
    The accepted path must already pass its original local continuity gates.
    The signed endpoint AO overlap then fixes a gauge only; its magnitude is
    reported and never relabels the endpoint by a global maximum overlap.
    """
    from matrix_apoc.state import ExcitedState, transition_density_overlap
    q = path_qualification
    if (q.get('state_tracking') != 'APOC'
            or q.get('state_assignment_continuous') is not True
            or q.get('state_assignment_ambiguous') is not False
            or q.get('state_overlap', -1.) < q.get('state_tracking_overlap_threshold', .70)
            or q.get('selected_electronic_state') != candidate.state_id):
        raise ValueError('an identified locally qualified adiabatic path is required')
    if any(s.representation != REPRESENTATION or not s.source for s in (reference, candidate)):
        raise ValueError('identified Gaussian AO transition densities required')
    sl, sr, cross, rotation = _aligned_ao_pair(reference.source, candidate.source)
    left = ExcitedState(reference.state_id, reference.vector.reshape(len(sl), len(sl)))
    density = rotation @ candidate.vector.reshape(len(sr), len(sr)) @ rotation.T
    right = ExcitedState(candidate.state_id, density)
    overlap, phase = transition_density_overlap(left, right, cross,
        overlap_reference=sl, overlap_candidate=sr)
    if overlap <= np.sqrt(np.finfo(float).eps):
        raise ValueError('endpoint overlap cannot determine a numerically resolved phase')
    return dict(phase=float(phase), endpoint_overlap=float(overlap),
        selected_state_id=candidate.state_id, assignment_changed=False,
        local_path_overlap=float(q['state_overlap']),
        local_path_threshold=float(q.get('state_tracking_overlap_threshold', .70)),
        scope='phase of the supplied continuously followed adiabatic endpoint')
