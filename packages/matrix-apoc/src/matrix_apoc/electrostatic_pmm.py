"""Frozen-reference PMM with spatial one-electron electrostatic integrals.

No electronic optimization is performed. The numerical Gaussian integral
provider supplies AO matrices; APOC owns their retained-TDA-state projection.
"""
import hashlib
import tempfile
from pathlib import Path
import numpy as np

from .pmm import assign_pmm_roots


def project_tda_one_body(ao_operator, coefficients, amplitudes, occupied, virtual):
    """Signed particle-minus-hole matrix, relative to the frozen ground state."""
    if any(np.iscomplexobj(a) for a in [ao_operator, coefficients, amplitudes]):
        raise ValueError('real spin-free electronic operators required')
    c, x, op = (np.asarray(a, float) for a in (coefficients, amplitudes, ao_operator))
    oi, va = np.asarray(occupied, int), np.asarray(virtual, int)
    if (c.ndim != 2 or op.shape != (len(c), len(c)) or x.ndim != 2
            or oi.shape != va.shape or oi.shape != (x.shape[1],)
            or not all(np.isfinite(a).all() for a in [c, x, op])
            or not np.allclose(op, op.T, atol=1e-11, rtol=0)):
        raise ValueError('finite symmetric AO operator and compatible TDA arrays required')
    no, nv = np.unique(oi), np.unique(va)
    if (np.intersect1d(no, nv).size or np.any(oi < 0) or np.any(va < 0)
            or np.any(oi >= c.shape[1]) or np.any(va >= c.shape[1])
            or len(set(zip(oi, va))) != len(oi)
            or not np.allclose(x @ x.T, np.eye(len(x)), atol=1e-8, rtol=0)):
        raise ValueError('normalized orthogonal TDA roots and unique configurations required')
    t = np.zeros((len(x), len(no), len(nv)))
    t[:, np.searchsorted(no, oi), np.searchsorted(nv, va)] = x
    oo = c[:, no].T @ op @ c[:, no]
    vv = c[:, nv].T @ op @ c[:, nv]
    out = (np.einsum('ria,ab,sib->rs', t, vv, t, optimize=True)
           - np.einsum('ria,ji,sja->rs', t, oo, t, optimize=True))
    return (out+out.T)/2


def coulomb_ao_operator(molecule, points_bohr, charges_e, *, batch_size=64):
    """Exact Gaussian-AO attraction to given point charges, without SCF/TDA.

    Uses the established compiled libcint ``int1e_grids`` numerical provider,
    also used by SPARKS. Batching bounds memory; no charge or AO screening is
    introduced here. The electron charge supplies the explicit minus sign.
    """
    if np.iscomplexobj(points_bohr) or np.iscomplexobj(charges_e):
        raise ValueError('real electrostatic coordinates and charges required')
    points, q = np.asarray(points_bohr, float), np.asarray(charges_e, float)
    if (points.shape != (len(q), 3) or q.ndim != 1
            or not np.isfinite(points).all() or not np.isfinite(q).all()
            or int(batch_size) != batch_size or batch_size < 1):
        raise ValueError('finite point charges and a positive integral batch required')
    out = np.zeros((molecule.nao_nr(), molecule.nao_nr()))
    for start in range(0, len(q), batch_size):
        stop = min(start+batch_size, len(q))
        integrals = molecule.intor('int1e_grids', grids=points[start:stop], hermi=1)
        out -= np.einsum('p,pij->ij', q[start:stop], integrals, optimize=True)
    return (out+out.T)/2


def cached_coulomb_ao_operator(molecule, points_bohr, charges_e, cache_directory, *, batch_size=64):
    """Raw AO potential cache, independent of states, densities and clustering."""
    if np.iscomplexobj(points_bohr) or np.iscomplexobj(charges_e):
        raise ValueError('real electrostatic coordinates and charges required')
    points, charges = np.asarray(points_bohr, float), np.asarray(charges_e, float)
    if (charges.ndim != 1 or points.shape != (len(charges), 3)
            or not np.isfinite(points).all() or not np.isfinite(charges).all()):
        raise ValueError('finite point-charge coordinates and values required')
    key = hashlib.sha256(b'exact-AO-coulomb-bohr-electron.v1'+molecule.dumps().encode()
                         +points.tobytes()+charges.tobytes()).hexdigest()
    root = Path(cache_directory); root.mkdir(parents=True, exist_ok=True)
    target = root/(key+'.npz'); n = molecule.nao_nr()
    indices = np.tril_indices(n)
    if target.exists():
        with np.load(target, allow_pickle=False) as z:
            if str(z['identity_sha256']) != key or int(z['nao']) != n:
                raise ValueError('AO cache identity differs; preserve it')
            values = z['lower_triangle']
            if values.shape != indices[0].shape or not np.isfinite(values).all():
                raise ValueError('invalid cached AO potential')
        op = np.zeros((n, n)); op[indices] = values
        op = op+op.T-np.diag(np.diag(op))
        return op, key
    op = coulomb_ao_operator(molecule, points, charges, batch_size=batch_size)
    with tempfile.NamedTemporaryFile(dir=root, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream, identity_sha256=np.array(key), nao=np.array(n),
                            lower_triangle=op[indices])
    temporary.replace(target)
    return op, key


def diagonalize_pmm(energies_hartree, perturbation_hartree):
    """Assign all retained roots to the common unperturbed reference."""
    e, v = np.asarray(energies_hartree, float), np.asarray(perturbation_hartree, float)
    if (e.ndim != 1 or v.shape != (len(e), len(e)) or not np.isfinite(e).all()
            or not np.isfinite(v).all() or not np.allclose(v, v.T, atol=1e-11, rtol=0)):
        raise ValueError('finite energies and symmetric perturbation required')
    values, vectors = np.linalg.eigh(np.diag(e)+v)
    order = assign_pmm_roots(vectors)
    return values[order], vectors[:, order]


def project_ground_and_tda_one_body(ao_operator, coefficients, amplitudes, occupied, virtual):
    """S0 + singlet TDA states, after removing the common V00 identity.

    The singlet ground-to-excited one-body element is sqrt(2) times the spatial
    occupied-virtual contraction. Relative excitation energies must subsequently
    subtract the perturbed S0 eigenvalue, not its unperturbed zero.
    """
    excited = project_tda_one_body(ao_operator, coefficients, amplitudes, occupied, virtual)
    c, x = np.asarray(coefficients, float), np.asarray(amplitudes, float)
    oi, va = np.asarray(occupied, int), np.asarray(virtual, int)
    no, nv = np.unique(oi), np.unique(va)
    t = np.zeros((len(x), len(no), len(nv)))
    t[:, np.searchsorted(no, oi), np.searchsorted(nv, va)] = x
    ov = c[:, no].T @ np.asarray(ao_operator) @ c[:, nv]
    coupling = np.sqrt(2.)*np.einsum('ria,ia->r', t, ov)
    out = np.zeros((len(x)+1, len(x)+1))
    out[1:, 1:] = excited
    out[0, 1:] = coupling; out[1:, 0] = coupling
    return out


def relaxed_local_excitation_change(delta_ao_potential, ground_density,
                                     excited_relaxed_densities, overlap_ao):
    """First-order excitation changes around one sampled representative.

    Contract (D_s,relaxed - D_0) with (V_member - V_representative). Densities
    and integrals must use the same AO basis and geometry. This is a local
    first-order response, not a reconstruction of off-diagonal PMM couplings.
    """
    arrays = [delta_ao_potential, ground_density, excited_relaxed_densities, overlap_ao]
    if any(np.iscomplexobj(a) for a in arrays):
        raise ValueError('real spin-free densities and potential required')
    v, ground, excited, s = (np.asarray(a, float) for a in arrays)
    n = len(ground)
    if (ground.shape != (n, n) or v.shape != (n, n) or s.shape != (n, n)
            or excited.ndim != 3 or excited.shape[1:] != (n, n)
            or not all(np.isfinite(a).all() for a in [v, ground, excited, s])
            or not all(np.allclose(a, a.swapaxes(-1, -2), atol=1e-11, rtol=0)
                       for a in [v, ground, excited, s])):
        raise ValueError('finite symmetric matrices in one common AO basis required')
    difference = excited-ground
    if np.max(abs(np.einsum('rij,ji->r', difference, s)), initial=0) > 2e-6:
        raise ValueError('excited and ground densities have different electron numbers')
    return np.einsum('rij,ji->r', difference, v)


def evaluate_exact_pmm_ensemble(reference, molecule, frames_bohr, charges_e, *, batch_size=64,
                                include_ground_state=False, use_relaxed_densities=False):
    """Fixed vacuum states, exact Coulomb integrals, no orbital optimization."""
    frames, q = np.asarray(frames_bohr, float), np.asarray(charges_e, float)
    if frames.ndim != 3 or frames.shape[1:] != (len(q), 3):
        raise ValueError('frame/point-charge shapes differ')
    c = np.asarray(reference['coefficients'])
    overlap = molecule.intor_symmetric('int1e_ovlp')
    if not np.allclose(c.T @ overlap @ c, np.eye(c.shape[1]), atol=2e-6, rtol=0):
        raise ValueError('MO/integral basis convention mismatch')
    if use_relaxed_densities:
        required = {'ground_density_ao', 'excited_relaxed_densities_ao',
                    'reference_ao_potential', 'reference_kind', 'coordinates_bohr',
                    'relaxed_density_source_sha256', 'relaxed_density_native_label', 'electron_number'}
        if not required.issubset(reference):
            raise ValueError('complete qualified relaxed densities and reference field are required')
        nstates = len(reference['excitation_energies_hartree'])
        if (not include_ground_state
                or np.asarray(reference['excited_relaxed_densities_ao']).shape != (nstates, len(c), len(c))
                or len(reference['relaxed_density_source_sha256']) != nstates
                or any(len(str(h)) != 64 for h in reference['relaxed_density_source_sha256'])
                or str(reference['relaxed_density_native_label']) != 'ALPHA CI DENSITY MATRIX'):
            raise ValueError('every retained excited state requires a qualified relaxed density')
        kind = str(reference['reference_kind'])
        reference_field = np.asarray(reference['reference_ao_potential'], float)
        if kind not in {'vacuum', 'pcm', 'cluster'} or reference_field.shape != overlap.shape:
            raise ValueError('explicit vacuum/PCM/cluster reference field required')
        if kind == 'vacuum' and np.any(reference_field):
            raise ValueError('the isolated-solute reference field must be zero')
        if not np.allclose(reference['coordinates_bohr'], molecule.atom_coords(), atol=1e-8, rtol=0):
            raise ValueError('density and integral molecular geometries differ')
        relaxed_local_excitation_change(np.zeros_like(overlap), reference['ground_density_ao'],
            reference['excited_relaxed_densities_ao'], overlap)
        if abs(np.einsum('ij,ji->', reference['ground_density_ao'], overlap)
               -float(reference['electron_number'])) > 2e-6:
            raise ValueError('ground-state density electron number differs from its reference')
    else:
        reference_field = np.zeros_like(overlap)
    energies, vectors, perturbations, ground = [], [], [], []
    for frame in frames:
        ao = coulomb_ao_operator(molecule, frame, q, batch_size=batch_size)
        ao = ao-reference_field
        project = project_ground_and_tda_one_body if include_ground_state else project_tda_one_body
        v = project(ao, **{k: reference[k] for k in (
            'coefficients', 'amplitudes', 'occupied', 'virtual')})
        if use_relaxed_densities:
            v[np.arange(1, len(v)), np.arange(1, len(v))] = relaxed_local_excitation_change(
                ao, reference['ground_density_ao'], reference['excited_relaxed_densities_ao'], overlap)
        base = reference['excitation_energies_hartree']
        if include_ground_state:
            base = np.r_[0., base]
        e, u = diagonalize_pmm(base, v)
        energies.append(e[1:]-e[0] if include_ground_state else e)
        ground.append(e[0] if include_ground_state else 0.)
        vectors.append(u); perturbations.append(v)
    n = len(reference['excitation_energies_hartree'])
    m = n+int(include_ground_state)
    return dict(excitation_energies_hartree=np.array(energies).reshape(-1, n),
                eigenvectors=np.array(vectors).reshape(-1, m, m),
                perturbations_hartree=np.array(perturbations).reshape(-1, m, m),
                ground_eigenvalue_hartree=np.array(ground))
