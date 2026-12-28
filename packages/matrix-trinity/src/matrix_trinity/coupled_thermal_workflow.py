"""Registered NAC--LVC--thermofield orchestration owned by TRINITY/SATI.

Only completed, common-frame electronic data are consumed. The existing NAC,
thermal purification and stationary spectral owners perform every numerical
solve. No electronic acquisition, phase inference or curvature repair occurs.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np

from matrix_gf.harmonic import CM_PER_HARTREE
from .reference_nac_lvc import reference_nac_lvc
from .thermofield_lvc import (
    thermofield_parameters, weighted_thermofield_hamiltonian,
    gaussian_lanczos_profile,
)
from .vibronic_workflow import vibronic_json_value

REQUEST_SCHEMA = 'matrix.trinity.coupled_thermal_request.v1'
RESULT_SCHEMA = 'matrix.trinity.coupled_thermal_result.v1'


def _finite(value, shape, label):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f'{label}: real spin-free data required')
    array = np.asarray(raw, float)
    if array.size == 0 and np.prod(shape) == 0:
        array = array.reshape(shape)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{label}: finite shape {shape} required')
    return array


def _keys(data, required, label):
    if not isinstance(data, dict) or set(data) != set(required):
        raise ValueError(f'{label}: required fields are {sorted(required)}')


def run_coupled_thermal_workflow(configuration):
    """Convert qualified NACs, purify the harmonic trace and converge LVC.

    All frequencies/energies/gradients use cm^-1 and dimensionless reference
    oscillator coordinates. Native response vectors use Eh/bohr; their map
    uses bohr per dimensionless coordinate. Sources are real FC dipoles.
    HT, DVR, quadratic coupling and native frame/gauge alignment stay with
    their existing producers and are never silently approximated here.
    """
    request = deepcopy(configuration)
    _keys(request, {'schema', 'reference', 'operator', 'nuclear_model',
        'frequencies_cm', 'origins_cm', 'diagonal_gradients_cm',
        'initial_gradient_cm', 'transition_dipoles_au', 'cas_energies_hartree',
        'coordinate_map_bohr', 'couplings', 'temperature_K', 'controls'}, 'request')
    if request['schema'] != REQUEST_SCHEMA:
        raise ValueError('unsupported coupled thermal schema')
    if request['operator'] != 'FC' or request['nuclear_model'] != 'harmonic_LVC':
        raise ValueError('This thermofield owner requires FC harmonic_LVC; HT/DVR require prepared common operators')
    fields = prepare_coupled_reference(request)
    ref, f, origins, initial, dipoles, gradients, reports = (fields[k] for k in
        ('reference', 'frequencies_cm', 'origins_cm', 'initial_gradient_cm',
         'transition_dipoles_au', 'linear_couplings_cm', 'coupling_reports'))
    nm, ne = len(f), len(origins)
    controls = request['controls']
    _keys(controls, {'grid_cm', 'sigma_cm', 'weights', 'budgets', 'maximum_states',
        'maximum_bytes', 'maximum_steps', 'checkpoint_steps', 'relative_l1_tolerance',
        'basis_relative_l1_tolerance', 'reduce_components'}, 'controls')
    budgets = controls['budgets']
    if (not isinstance(budgets, list) or not budgets
            or any(isinstance(b, bool) or not isinstance(b, int) or b < 0 for b in budgets)
            or any(b <= a for a, b in zip(budgets, budgets[1:]))):
        raise ValueError('strictly increasing explicit integer oscillator budgets required')
    weights = controls['weights']
    if (not isinstance(weights, list) or len(weights) != 2*nm
            or any(isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in weights)):
        raise ValueError('positive integer weights for both physical and auxiliary oscillators required')
    grid = np.asarray(controls['grid_cm'], float)
    if grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError('finite increasing spectral axis required')
    for key in ('sigma_cm', 'relative_l1_tolerance', 'basis_relative_l1_tolerance'):
        if not np.isfinite(controls[key]) or controls[key] <= 0:
            raise ValueError('positive finite linewidth and convergence criteria required')
    for key in ('maximum_states', 'maximum_bytes', 'maximum_steps', 'checkpoint_steps'):
        if isinstance(controls[key], bool) or not isinstance(controls[key], int) or controls[key] < 1:
            raise ValueError('positive explicit integer resource/iteration limits required')
    if not isinstance(controls['reduce_components'], bool):
        raise ValueError('explicit component-reduction policy required')
    doubled_f, shifted, doubled_g, occupations = thermofield_parameters(
        f, np.diag(origins), gradients, initial, request['temperature_K'])
    convergence, previous = [], None
    norm = float(np.sum(dipoles**2))
    if norm <= 0:
        raise ValueError('nonzero optical source required')
    for budget in budgets:
        matrix, basis = weighted_thermofield_hamiltonian(doubled_f, shifted, doubled_g,
            weights, budget, maximum_states=controls['maximum_states'], maximum_bytes=controls['maximum_bytes'])
        density, quadrature = gaussian_lanczos_profile(matrix, dipoles, grid,
            sigma_cm=controls['sigma_cm'], maximum_steps=controls['maximum_steps'],
            checkpoint_steps=controls['checkpoint_steps'], relative_l1_tolerance=controls['relative_l1_tolerance'],
            reduce_components=controls['reduce_components'])
        delta = None if previous is None else float(np.trapezoid(abs(density-previous), grid)/norm)
        convergence.append(dict(basis=basis, quadrature=quadrature, relative_l1_basis_change=delta))
        previous = density
        del matrix
    converged = len(budgets) > 1 and convergence[-1]['relative_l1_basis_change'] <= controls['basis_relative_l1_tolerance']
    identity = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return vibronic_json_value(dict(schema=RESULT_SCHEMA, configuration_sha256=identity,
        status='basis_and_quadrature_checks_passed' if converged else 'basis_convergence_pending',
        reference=ref, temperature_K=request['temperature_K'], thermal_occupations=occupations,
        couplings=reports, linear_couplings_cm=gradients, convergence=convergence,
        wavenumbers_cm=grid, density_au2_per_cm=density, squared_dipole_source_strength_au2=norm,
        photon_energy_factor_applied=False,
        scope='Harmonic initial-state FC LVC thermal spectral density; no HT, DVR or electronic acquisition inferred'))


def prepare_coupled_reference(request, *, allow_empty_bath=False):
    """Validate and assemble the shared signed reference, without a spectral solve."""
    ref = request['reference']
    _keys(ref, {'coordinate_basis_id', 'geometry_id', 'electronic_gauge_id',
                'electronic_state_labels', 'joint_phase_qualification', 'source_sha256'}, 'reference')
    labels = ref['electronic_state_labels']
    if (not isinstance(labels, list) or len(labels) < 1 or len(set(labels)) != len(labels)
            or not all(isinstance(x, str) and x for x in labels)
            or not all(isinstance(ref[k], str) and ref[k] for k in
                       ('coordinate_basis_id', 'geometry_id', 'electronic_gauge_id'))
            or ref['joint_phase_qualification'] != 'PASS'):
        raise ValueError('Identified common coordinates, states and qualified joint optical/NAC phases required')
    fingerprints = ref['source_sha256']
    if (not isinstance(fingerprints, dict) or not fingerprints
            or not all(isinstance(x, str) and len(x) == 64 and
                       all(c in '0123456789abcdef' for c in x) for x in fingerprints.values())):
        raise ValueError('Explicit source SHA256 fingerprints required')
    f = np.asarray(request['frequencies_cm'], float)
    if f.ndim != 1 or (not len(f) and not allow_empty_bath) or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError('positive finite initial harmonic frequencies required')
    nm, ne = len(f), len(labels)
    origins = _finite(request['origins_cm'], (ne,), 'origins')
    cas = _finite(request['cas_energies_hartree'], (ne,), 'CAS energies')
    diagonal = _finite(request['diagonal_gradients_cm'], (nm, ne), 'tuning gradients')
    initial = _finite(request['initial_gradient_cm'], (nm,), 'initial residual gradient')
    dipoles = _finite(request['transition_dipoles_au'], (ne, 3), 'FC dipoles')
    mapping = np.asarray(request['coordinate_map_bohr'], float)
    if (mapping.ndim != 2 or mapping.shape[0] % 3 or mapping.shape[0] < 3
            or mapping.shape[1] != nm or not np.isfinite(mapping).all()):
        raise ValueError('finite atom-ordered Cartesian-to-reference nuclear map required')
    gradients = np.zeros((nm, ne, ne))
    gradients[:, np.arange(ne), np.arange(ne)] = diagonal
    reports, seen = [], set()
    if not isinstance(request['couplings'], list):
        raise ValueError('explicit coupling list required; an empty list selects the uncoupled control')
    for pair in request['couplings']:
        required = {'states', 'coordinate_basis_id', 'geometry_id', 'electronic_gauge_id',
                    'phase_sign', 'response'}
        _keys(pair, required, 'coupling')
        if any(pair[k] != ref[k] for k in ('coordinate_basis_id', 'geometry_id', 'electronic_gauge_id')):
            raise ValueError('Coupling frame/gauge differs from the common reference')
        if len(pair['states']) != 2 or any(x not in labels for x in pair['states']):
            raise ValueError('two identified electronic states required')
        i, j = (labels.index(x) for x in pair['states'])
        if i >= j or (i, j) in seen or pair['phase_sign'] not in (-1, 1):
            raise ValueError('unique ordered pairs and explicit relative signs required')
        seen.add((i, j))
        response = pair['response']
        if set(response) == {'energy_weighted_cartesian_hartree_per_bohr'}:
            weighted = response['energy_weighted_cartesian_hartree_per_bohr']
        elif set(response) == {'native_log', 'native_iop10', 'selected_state', 'sha256'}:
            from matrix_gaussian.casscf_nac import read_gdv_casscf_energy_weighted_nac
            path = Path(response['native_log'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != response['sha256']:
                raise ValueError('Native response fingerprint differs')
            parsed = read_gdv_casscf_energy_weighted_nac(path, atom_count=mapping.shape[0]//3,
                native_iop10=response['native_iop10'], selected_state=response['selected_state'])
            weighted = parsed['energy_weighted_cartesian_hartree_per_bohr']
        else:
            raise ValueError('Provide a qualified common-frame vector or an identified completed native log')
        weighted = _finite(weighted, (mapping.shape[0]//3, 3), 'energy-weighted response')
        report = reference_nac_lvc(pair['phase_sign']*weighted, cas[j]-cas[i],
            (origins[j]-origins[i])/CM_PER_HARTREE, mapping,
            electronic_state_labels=pair['states'], coordinate_basis_id=ref['coordinate_basis_id'],
            source_convention='bra_i_dH_CAS_ket_j_Eh_per_bohr')
        gradients[:, i, j] = gradients[:, j, i] = report['linear_vibronic_couplings_hartree']*CM_PER_HARTREE
        reports.append(report)
    return dict(reference=ref, frequencies_cm=f, origins_cm=origins,
        initial_gradient_cm=initial, transition_dipoles_au=dipoles,
        linear_couplings_cm=gradients, coupling_reports=reports,
        coordinate_map_bohr=mapping)


__all__ = ['run_coupled_thermal_workflow', 'prepare_coupled_reference']
