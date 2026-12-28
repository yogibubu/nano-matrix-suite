"""LINK electronic-backend adapters for APOC's backend-neutral PMM tool.

GDV remains the electronic backend; MATRIX-Gaussian supplies native checkpoint
utilities. No PySCF calculation or rounded printed amplitude enters this path.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile
import numpy as np


def _native_checkpoint_record(checkpoint, directory_text, record, *, dtype='<f8'):
    """Full precision contiguous eight-byte native record, validated by directory.

    Directory addresses are supplied by GDV rwfdump, not guessed from a file
    signature. Only the directory is parsed as text; numeric dump values are
    deliberately ignored. Unsupported fragmented records fail explicitly.
    """
    entries, numbers = {}, []
    for line in directory_text.splitlines():
        if 'Dump of file' in line:
            break
        fields = line.split()
        if fields and fields[0] == 'Number':
            numbers = list(map(int, fields[1:]))
        elif fields and fields[0] in {'Base', 'End', 'End1', 'Length'}:
            for n, value in zip(numbers, map(int, fields[1:])):
                entries.setdefault(n, {})[fields[0]] = value
    e = entries.get(record, {})
    if (set(e) != {'Base', 'End', 'End1', 'Length'} or e['Base'] < 0
            or e['Length'] <= 0 or e['End']-e['Base'] != e['Length']
            or e['End1'] != e['End']):
        raise ValueError(f'native checkpoint record {record} is absent or fragmented')
    if e['End']*8 > Path(checkpoint).stat().st_size:
        raise ValueError('native checkpoint directory lies outside the file')
    data = np.fromfile(checkpoint, dtype=dtype, count=e['Length'], offset=e['Base']*8)
    if len(data) != e['Length']:
        raise ValueError('truncated native checkpoint record')
    return data


def read_gdv_tda_checkpoint(checkpoint, work_directory, *, gdv_executable):
    """Recover all retained real restricted-singlet TDA roots losslessly.

    Supported GDV native contract: little-endian eight-byte checkpoint words,
    12 integer restart-header words and a full square MO basis. Every assumption
    is checked against independent FCHK energies, MO coefficients and density.
    """
    from matrix_gaussian.scf_checkpoint import (gaussian_checkpoint_tool,
                                               overlap_from_complete_orbitals,
                                               packed_symmetric_to_square,
                                               read_gaussian_binary_arrays)
    from matrix_gaussian.fchk import _read_fchk_blocks
    source = Path(checkpoint).resolve()
    root = Path(work_directory).resolve(); root.mkdir(parents=True, exist_ok=True)
    fchk = root/'reference.fchk'
    subprocess.run([gaussian_checkpoint_tool('formchk', gaussian_executable=gdv_executable),
                    '-3', str(source), str(fchk)], check=True, capture_output=True, text=True)
    b = _read_fchk_blocks(fchk)
    faf = root/'reference.faf'
    subprocess.run([gaussian_checkpoint_tool('formchk', gaussian_executable=gdv_executable),
                    '-faf', str(source), str(faf)], check=True, capture_output=True, text=True)
    binary = read_gaussian_binary_arrays(faf, labels=['ETRAN EXCITED STATE ENERGIES', 'ALPHA MO COEFFICIENTS',
                                                        'ALPHA SCF DENSITY MATRIX',
                                                        'ALPHA CI RHO(1) DENSITY MATRIX',
                                                        'COORDINATES OF EACH SHELL'])
    header = fchk.read_text().splitlines()[1].upper()
    if 'TDA' not in header:
        raise ValueError('native TDA checkpoint required; full TDDFT is not TDA')
    n = int(b['Number of basis functions']); m = int(b['Number of independent functions'])
    no = int(b['Number of alpha electrons'])
    if int(b['Number of beta electrons']) != no or n != m:
        raise ValueError('restricted closed-shell full-rank checkpoint required')
    with tempfile.TemporaryDirectory(dir=root, prefix='native-index-') as tmp:
        index = Path(tmp)/'635.txt'
        subprocess.run([gaussian_checkpoint_tool('rwfdump', gaussian_executable=gdv_executable),
                        str(source), str(index), '635R'], check=True, capture_output=True, text=True)
        text = index.read_text()
        raw = _native_checkpoint_record(source, text, 635)
        native_c = _native_checkpoint_record(source, text, 524).reshape((n, m), order='F')
    ir = raw[:12].view('<i8')
    count, dimension, capacity = int(ir[0]), int(ir[1]), int(ir[6])
    nv = m-no
    if (not 0 < count <= capacity or dimension % (2*nv)
            or len(raw) != 12+2*dimension*capacity+capacity
            or int(ir[3]) != dimension//2 or int(ir[5]) != dimension//2
            or any(ir[i] != 0 for i in [2, 4, 7, 8])):
        raise ValueError('unsupported GDV TDA restart layout or spin blocks')
    na = dimension//(2*nv); frozen = no-na
    if frozen < 0:
        raise ValueError('invalid frozen occupied count')
    plus = raw[12:12+dimension*capacity].reshape(capacity, dimension)[:count]
    minus = raw[12+dimension*capacity:12+2*dimension*capacity].reshape(capacity, dimension)[:count]
    # GDV may retain the duplicate TDA vectors in a different root order.
    # Preserve the plus block and its energy order; qualify the duplicate by
    # a bijective permutation, then check the selected density independently.
    duplicate_order = np.argmax(abs(plus @ minus.T), axis=1)
    if (len(set(duplicate_order.tolist())) != count
            or not np.allclose(plus, minus[duplicate_order], atol=1e-12, rtol=0)):
        raise ValueError('TDA X+Y and X-Y differ beyond a root permutation')
    if not np.allclose(plus[:, :dimension//2], plus[:, dimension//2:], atol=1e-12, rtol=0):
        raise ValueError('spin-adapted singlet amplitudes required')
    x = np.sqrt(2.)*plus[:, :dimension//2]
    if not np.allclose(x @ x.T, np.eye(count), atol=1e-8, rtol=0):
        raise ValueError('native TDA amplitudes are not normalized and orthogonal')
    energies = raw[12+2*dimension*capacity:][:count].copy()
    etran = binary['ETRAN EXCITED STATE ENERGIES'].values[:count]-float(b['SCF Energy'])
    if not np.allclose(energies, etran, atol=2e-12, rtol=0):
        raise ValueError('restart and independently formatted excitation energies differ')
    c = binary['ALPHA MO COEFFICIENTS'].values.reshape(m, n).T
    if not np.allclose(c, native_c, atol=1e-13, rtol=1e-13):
        raise ValueError('native checkpoint address/endian convention failed MO check')
    s = overlap_from_complete_orbitals(c)
    if s is None:
        raise ValueError('complete MO basis does not recover its AO metric')
    ao_atom = []
    for shell, atom in zip(b['Shell types'], b['Shell to atom map']):
        shell = int(shell)
        size = 4 if shell == -1 else (2*abs(shell)+1 if shell < -1
                                      else (shell+1)*(shell+2)//2)
        ao_atom.extend([int(atom)-1]*size)
    if len(ao_atom) != n:
        raise ValueError('Gaussian shell map and AO dimension differ')
    t = x.reshape(count, na, nv)
    co, cv = c[:, frozen:no], c[:, no:]
    ci = 2*packed_symmetric_to_square(binary['ALPHA CI RHO(1) DENSITY MATRIX'].values, n)
    if 'ALPHA SCF DENSITY MATRIX' in binary:
        scf = 2*packed_symmetric_to_square(binary['ALPHA SCF DENSITY MATRIX'].values, n)
        ground_density_source = 'native SCF density array'
    else:
        # A Density=Current checkpoint can omit the separate SCF array.
        # Occupied restricted SCF orbitals define the identical ground density.
        scf = 2*c[:, :no] @ c[:, :no].T
        ground_density_source = 'native occupied SCF orbitals'
    target = int(np.asarray(b['ETran scalars'])[4])-1
    tt = t[target]
    p = cv @ (tt.T @ tt) @ cv.T-co @ (tt @ tt.T) @ co.T
    density_residual = float(np.max(abs(p-(ci-scf))))
    if density_residual > 2e-8:
        raise ValueError(f'native TDA one-body density mismatch: {density_residual}')
    shell_coordinates = binary['COORDINATES OF EACH SHELL'].values.reshape(-1, 3)
    shell_atoms = np.asarray(b['Shell to atom map'], int)-1
    coordinates = np.empty((len(b['Atomic numbers']), 3))
    for atom in range(len(coordinates)):
        centers = shell_coordinates[shell_atoms == atom]
        if not len(centers) or not np.allclose(centers, centers[0], atol=1e-13, rtol=0):
            raise ValueError('native shell centers do not define one atomic geometry')
        coordinates[atom] = centers[0]
    if not np.allclose(coordinates, np.asarray(b['Current cartesian coordinates']).reshape(-1, 3),
                       atol=1e-7, rtol=0):
        raise ValueError('native and formatted atomic geometries differ')
    report = dict(backend='GDV', native_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  full_signed_amplitudes=True, roots=count, occupied=no, frozen_occupied=frozen,
                  virtual=nv, one_body_density_max_residual=density_residual,
                  native_energy_max_residual=float(np.max(abs(energies-etran))))
    report['ground_density_source'] = ground_density_source
    report['selected_root'] = target+1
    report['duplicate_vector_root_order'] = (duplicate_order+1).tolist()
    return dict(coefficients=c, overlap=s, amplitudes=x,
                occupied=np.repeat(np.arange(frozen, no), nv),
                virtual=np.tile(np.arange(no, m), na), ao_atom=np.array(ao_atom),
                coordinates_bohr=coordinates,
                excitation_energies_hartree=energies, report=report)


def export_gdv_pmm_reference(checkpoint, work_directory, point_charges_electron,
                             point_coordinates_bohr, *, gdv_executable):
    """LINK/GDV to APOC: frozen-root atomic-potential PMM reference."""
    from matrix_apoc.pmm import (ElectronicPMMReference, tda_atomic_potential_operators,
                                 _atomic_point_charge_potential, save_pmm_reference)
    data = read_gdv_tda_checkpoint(checkpoint, work_directory, gdv_executable=gdv_executable)
    operators = tda_atomic_potential_operators(**{k: data[k] for k in (
        'coefficients', 'overlap', 'amplitudes', 'occupied', 'virtual', 'ao_atom')})
    q = np.asarray(point_charges_electron, float); xyz = np.asarray(point_coordinates_bohr, float)
    potential, _ = _atomic_point_charge_potential(data['coordinates_bohr'], xyz, q, derivatives=False)
    reference = ElectronicPMMReference(data['coordinates_bohr'], q, xyz, potential,
                                       data['excitation_energies_hartree'], operators)
    report = dict(data['report'], owner='APOC', backend_owner='LINK',
                  approximation='fixed-orbital atomic-Mulliken-potential projection',
                  constant_potential_max_residual=float(np.max(abs(operators.sum(axis=0)))))
    root = Path(work_directory)
    save_pmm_reference(root/'reference.npz', reference,
                       **{k: data[k] for k in ('coefficients', 'amplitudes', 'occupied', 'virtual')})
    (root/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    return reference, report


def load_gdv_pmm_integral_context(reference_directory):
    """Reuse GDV states with the existing APOC Gaussian-AO integral adapter.

    No SCF/TDA or new electronic reference is calculated. The existing APOC
    adapter determines basis conventions; full-precision native GDV MO values
    replace text MO values after the AO permutation/normalization is identified.
    Native transition dipoles independently qualify phases and AO conventions.
    """
    from matrix_apoc.state import electronic_state_from_gaussian_fchk
    from matrix_apoc.population import pyscf_molecule_from_electronic_state
    from matrix_gaussian.fchk import _read_fchk_blocks
    from matrix_gaussian.scf_checkpoint import read_gaussian_binary_arrays
    root = Path(reference_directory)
    state = electronic_state_from_gaussian_fchk(root/'reference.fchk')
    mol = pyscf_molecule_from_electronic_state(state)
    b = _read_fchk_blocks(root/'reference.fchk')
    with np.load(root/'reference.npz', allow_pickle=False) as z:
        c, x, oi, va, xyz, energies = (z[k] for k in (
            'coefficients', 'amplitudes', 'occupied', 'virtual', 'coordinates_bohr',
            'excitation_energies_hartree'))
    text_c = np.asarray(b['Alpha MO coefficients']).reshape(c.shape[1], c.shape[0]).T
    converted = state.mo_coefficients[0]
    transform = np.linalg.solve(text_c.T, converted.T).T
    permutation = np.argmax(abs(transform), axis=1)
    phases = np.sign(transform[np.arange(len(transform)), permutation])
    if len(np.unique(permutation)) != len(permutation):
        raise ValueError('Gaussian AO conversion is not a one-to-one shell convention')
    remainder = transform.copy(); remainder[np.arange(len(transform)), permutation] = 0
    if np.max(abs(remainder)) > 1e-7:
        raise ValueError('Gaussian AO conversion is not a signed normalized permutation')
    mol.set_geom_(xyz, unit='Bohr')
    # Pure spherical AOs have unit normalization on both sides. Cartesian
    # conventions retain the adapter's explicitly determined normalization.
    scales = transform[np.arange(len(transform)), permutation]
    if not mol.cart:
        if not np.allclose(abs(scales), 1, atol=1e-7, rtol=0):
            raise ValueError('unsupported spherical AO normalization')
        scales = phases
    cp = c[permutation]*scales[:, None]
    overlap = mol.intor_symmetric('int1e_ovlp')
    metric_residual = float(abs(cp.T @ overlap @ cp-np.eye(len(cp))).max())
    if metric_residual > 2e-6:
        raise ValueError(f'native MO/integral metric mismatch: {metric_residual}')
    position = mol.intor('int1e_r', comp=3, hermi=1)
    no, nv = np.unique(oi), np.unique(va)
    t = x.reshape(len(x), len(no), len(nv))
    mu = -np.sqrt(2.)*np.einsum('ria,kia->rk', t,
        np.einsum('mi,kmn,na->kia', cp[:, no], position, cp[:, nv], optimize=True))
    native = read_gaussian_binary_arrays(root/'reference.faf',
        labels=['ETRAN ELECTRIC TRANSITION DIPOLE (L)'])
    dipoles = native['ETRAN ELECTRIC TRANSITION DIPOLE (L)'].values.reshape(-1, 3)
    errors = np.minimum(np.linalg.norm(mu-dipoles, axis=1), np.linalg.norm(mu+dipoles, axis=1))
    if errors.max() > 2e-6:
        raise ValueError(f'native transition-dipole/integral mismatch: {errors.max()}')
    return dict(molecule=mol, coefficients=cp, amplitudes=x, occupied=oi, virtual=va,
                excitation_energies_hartree=energies, position_integrals=position,
                report=dict(new_scf_calculations=0, new_tda_calculations=0,
                    native_mo_metric_max_residual=metric_residual,
                    native_transition_dipole_max_residual_au=float(errors.max()),
                    ao_permutation=permutation.tolist()))


def read_gdv_relaxed_density(faf_path, overlap_ao, electron_number):
    """Import the restricted relaxed property density, never CIS RHO(1).

    GDV's analytic-response SaveZV path stores the Z-vector-corrected density
    under CI DENSITY. CIS RHO(1) is the distinct unrelaxed TDA density. The latter
    must never be silently substituted for a missing relaxed density.
    Returned matrices remain in the native Gaussian AO convention.
    """
    from matrix_gaussian.scf_checkpoint import (read_gaussian_binary_arrays,
                                               packed_symmetric_to_square,
                                               GaussianSCFCheckpointError)
    label = 'ALPHA CI DENSITY MATRIX'
    try:
        arrays = read_gaussian_binary_arrays(faf_path, labels=[label])
    except GaussianSCFCheckpointError as exc:
        raise ValueError('Missing relaxed GDV CI density; CIS RHO(1) is not a substitute') from exc
    s = np.asarray(overlap_ao, float)
    density = 2*packed_symmetric_to_square(arrays[label].values, len(s))
    trace = float(np.einsum('ij,ji->', density, s))
    if (s.ndim != 2 or s.shape != density.shape or not np.isfinite(density).all()
            or abs(trace-float(electron_number)) > 2e-6):
        raise ValueError('restricted relaxed CI density and AO metric/electron count differ')
    return density, dict(density_kind='relaxed analytic-response CI property density',
        native_label=label, spin_factor=2, electron_number=trace,
        source_sha256=hashlib.sha256(Path(faf_path).read_bytes()).hexdigest(),
        geometry_and_state_identity_require_separate_qualification=True)
