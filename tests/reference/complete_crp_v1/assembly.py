"""Versioned SAM--LAM--rotation assembly of a complete microcanonical CRP.

The resident transmission, occupation and spectrum owners calculate the inputs.
This module assembles them, checks independent closure, and exposes the resolved
flux to ME. It never derives a microcanonical probability from a thermal rate.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from .advanced_tunneling import rates_from_cumulative_probability
from .master_equation.molecular_inputs import MicrocanonicalFlux, ResolvedMicrocanonicalFlux

PROTOCOL_ID = 'kinetics-complete-crp.v1'
SCHEMA = 'matrix.kinetics.complete_crp.request.v1'


def _array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f'{name}: real values required')
    a = np.asarray(value, float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f'{name}: finite nonempty vector required')
    return a


def _evidence(item, name):
    """Require content-addressed upstream evidence; no implicit certification."""
    if not isinstance(item, dict) or not item.get('owner'):
        raise ValueError(f'{name}: upstream owner required')
    digest = item.get('sha256', '')
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError(f'{name}: upstream SHA-256 required')


def assemble_complete_crp(configuration):
    """Assemble certified SAM N(E) with discrete LAM and J-resolved rotation.

    The separable sector approximation is explicit. Correlated LAM levels may
    be supplied as a joint spectrum covering several modes. Rotation weights
    already contain M and spin/symmetry factors; no factor (2J+1) is inserted.
    Path multiplicity is applied once to the final flux. The SAM owner must
    certify zero flux below its supplied physical open-channel threshold.
    Positive spectral shifts then require no extrapolation at either end.
    """
    from matrix_rovib.statistical_convolution import convolve_discrete_measure

    verify_complete_crp_lock()
    request = deepcopy(configuration)
    if request.pop('schema', None) != SCHEMA:
        raise ValueError('unsupported complete CRP schema')
    required = {'energy_reference', 'basis_id', 'bound_mode_ids', 'sam', 'lam',
                'rotation', 'path_degeneracy', 'validation'}
    if set(request) != required:
        raise ValueError('complete CRP request fields differ from versioned contract')
    reference, basis = request['energy_reference'], request['basis_id']
    if not isinstance(reference, str) or not reference.strip() or not isinstance(basis, str) or not basis.strip():
        raise ValueError('explicit absolute reference and ESALC-I basis required')
    modes = request['bound_mode_ids']
    if not isinstance(modes, list) or not modes or any(not isinstance(m, str) or not m for m in modes) or len(set(modes)) != len(modes):
        raise ValueError('unique bound transverse mode identities required')
    sam = request['sam']
    _evidence(sam['evidence'], 'SAM')
    if sam['energy_reference'] != reference or sam['basis_id'] != basis:
        raise ValueError('SAM absolute reference or coordinate basis mismatch')
    if sam['method'] not in {'sctst', 'sct', 'sctst_sct_continuation'}:
        raise ValueError('an evaluated physical transmission method is required')
    if sam['method'] == 'sctst_sct_continuation':
        _evidence(sam.get('continuation_evidence'), 'SCTST-SCT continuation')
    cert = sam['qualification']
    for name in ('reactive_mode_excluded', 'metric_terms_included', 'zpe_counted_once',
                 'occupation_domain_complete', 'regularization_qualified',
                 'action_domain_qualified', 'channel_exclusions_quantified'):
        if cert.get(name) is not True:
            raise ValueError(f'SAM qualification missing: {name}')
    if cert.get('statistics') not in {'frozen_parallel_wang_landau', 'exact_enumeration'}:
        raise ValueError('frozen parallel WL or exact small-system enumeration required')
    if cert['statistics'] == 'frozen_parallel_wang_landau':
        for name in ('measurement_complete', 'independent_replicas', 'energy_range_complete'):
            if cert.get(name) is not True:
                raise ValueError(f'frozen WL qualification missing: {name}')
    if sam.get('path_degeneracy_included') is not False:
        raise ValueError('SAM must declare that path multiplicity is not yet included')
    if sam.get('already_included_sectors') != ['SAM']:
        raise ValueError('SAM source must exclude LAM and rotation')
    energy = _array(sam['energy_cm'], 'SAM energy')
    values = _array(sam['crp'], 'SAM CRP')
    if len(energy) < 3 or values.shape != energy.shape or np.any(values < 0):
        raise ValueError('matched nonnegative SAM CRP on at least three energies required')
    step = energy[1] - energy[0]
    if step <= 0 or not np.allclose(np.diff(energy), step, rtol=1e-10, atol=1e-10):
        raise ValueError('uniform ordered energy grid required')
    threshold = float(sam['physical_open_threshold_cm'])
    if not np.isfinite(threshold) or energy[0] > threshold or np.any(values[energy < threshold] != 0):
        raise ValueError('physical threshold must certify exact zero flux below source support')
    # Validate the existing flux contract before extending its statistical sectors.
    MicrocanonicalFlux(energy, values, reference, ('SAM',), sam['evidence'])
    covered = list(sam['mode_ids'])
    if len(set(covered)) != len(covered) or not set(covered) <= set(modes):
        raise ValueError('SAM mode coverage invalid')
    lam = request['lam']
    if not isinstance(lam, list):
        raise ValueError('explicit LAM spectrum list required, including an empty list')
    for spectrum in lam:
        _evidence(spectrum['evidence'], 'LAM')
        if spectrum['fit_protocol'] != 'dvr-sparse-analytic-fit.v1' or spectrum['validated'] is not True:
            raise ValueError('LAM requires a validated resident analytic-fit DVR spectrum')
        ids = spectrum['mode_ids']
        if not isinstance(ids, list) or not ids or any(not isinstance(m, str) for m in ids) or len(set(ids)) != len(ids) or set(ids) & set(covered) or not set(ids) <= set(modes):
            raise ValueError('LAM/SAM duplicate or missing mode identity')
        covered.extend(ids)
        levels = _array(spectrum['excitation_cm'], 'LAM levels')
        weights = _array(spectrum['weights'], 'LAM weights')
        zpe = float(spectrum['zero_point_cm'])
        if levels.shape != weights.shape or np.any(levels < 0) or np.any(weights < 0) or not np.any(weights > 0) or not np.isfinite(zpe) or zpe < 0:
            raise ValueError('nonnegative LAM excitation, ZPE and spectral weights required')
        if not np.any((levels == 0) & (weights > 0)):
            raise ValueError('LAM spectrum must include its populated ground level')
        values = convolve_discrete_measure(values, step, levels + zpe, weights,
                                          algorithm='positive_direct')[:len(energy)]
    if set(covered) != set(modes):
        raise ValueError('every bound transverse mode must belong to SAM or LAM exactly once')
    rotation = request['rotation']
    _evidence(rotation['evidence'], 'rotation')
    if rotation['weights_include_m_degeneracy'] is not True or rotation['symmetry_and_spin_included'] is not True:
        raise ValueError('rotation M, symmetry and spin conventions must be explicit')
    blocks = rotation['blocks']
    if not blocks:
        raise ValueError('J-resolved rotor spectrum required')
    all_e, all_j, all_n = [], [], []
    used = set()
    for block in blocks:
        j = float(block['j'])
        if not np.isfinite(j) or j < 0 or abs(2*j-round(2*j)) > 1e-12 or j in used:
            raise ValueError('unique integer or half-integer J blocks required')
        used.add(j)
        levels = _array(block['excitation_cm'], 'rotational levels')
        weights = _array(block['weights'], 'rotational weights')
        if levels.shape != weights.shape or np.any(levels < 0) or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError('matched nonnegative resolved rotor spectrum required')
        row = convolve_discrete_measure(values, step, levels, weights,
                                       algorithm='positive_direct')[:len(energy)]
        all_e.append(energy); all_j.append(np.full(len(energy), j)); all_n.append(row)
    ordered_j = np.array(sorted(used))
    if ordered_j[0] not in (0., .5) or not np.array_equal(ordered_j, ordered_j[0] + np.arange(len(ordered_j))):
        raise ValueError('complete consecutive J sectors from 0 or 1/2 required')
    degeneracy = float(request['path_degeneracy'])
    if not np.isfinite(degeneracy) or degeneracy <= 0:
        raise ValueError('positive path multiplicity required')
    matrix = np.array(all_n) * degeneracy
    total = matrix.sum(axis=0)
    validation = request['validation']
    _evidence(validation['evidence'], 'independent closure')
    temperatures = _array(validation['temperatures_K'], 'temperatures')
    partition = _array(validation['log_reactant_partition'], 'reactant partition')
    expected = _array(validation['independent_rates'], 'independent canonical rates')
    tolerance = float(validation['relative_tolerance'])
    if tolerance <= 0 or tolerance > .1 or not np.isfinite(tolerance) or np.any(expected <= 0):
        raise ValueError('positive closure rates and explicit tolerance <=10% required')
    rates = rates_from_cumulative_probability(energy, total, temperatures_K=temperatures,
                                             log_reactant_partition=partition)['rates_s1']
    if expected.shape != rates.shape:
        raise ValueError('independent canonical rate grid mismatch')
    error = np.abs(rates / expected - 1)
    bounds = {}
    for name in ('omitted_occupation_relative_bound', 'omitted_spectrum_relative_bound',
                 'energy_tail_relative_bound', 'j_tail_relative_bound', 'grid_refinement_relative_error',
                 'sampling_relative_standard_error'):
        bound = _array(validation[name], name)
        if bound.shape != rates.shape or np.any(bound < 0) or np.any(bound > tolerance):
            raise ValueError(f'unqualified convergence bound: {name}')
        bounds[name] = bound.tolist()
    if np.any(np.sum(list(bounds.values()), axis=0) > tolerance):
        raise ValueError('combined convergence error budget exceeds tolerance')
    if np.any(error > tolerance):
        raise ValueError(f'independent canonical closure failed: maximum relative error {error.max():.6g}')
    digest = hashlib.sha256(json.dumps(configuration, sort_keys=True, allow_nan=False).encode()).hexdigest()
    resolved = ResolvedMicrocanonicalFlux(np.concatenate(all_e), np.concatenate(all_j),
        matrix.ravel(), reference, ('SAM', 'LAM', 'rotation'),
        {'protocol_id': PROTOCOL_ID, 'request_sha256': digest, 'basis_id': basis,
         'statistical_model': 'separable supplied SAM/LAM/rotation spectra',
         'path_degeneracy_applied': degeneracy, 'j_degeneracy_applied_by_assembler': False})
    return dict(schema='matrix.kinetics.complete_crp.result.v1', protocol_id=PROTOCOL_ID,
        request_sha256=digest, energy_cm=resolved.energy_cm.tolist(), j=resolved.j.tolist(),
        crp=resolved.crp.tolist(), energy_reference=reference,
        included_sectors=list(resolved.included_sectors), provenance=resolved.provenance,
        total_energy_cm=energy.tolist(), total_crp=total.tolist(),
        temperatures_K=temperatures.tolist(), canonical_rates=rates.tolist(),
        canonical_relative_error=error.tolist(), convergence_bounds=bounds,
        statistical_model='separable supplied SAM/LAM/rotation spectra',
        support_policy='exact zero below physical SAM threshold; no upper extrapolation',
        qualified=True)


def run_complete_crp_request(request_path):
    """KEYMAKER file entrypoint; electronic acquisition stays with its owners."""
    return assemble_complete_crp(json.loads(Path(request_path).read_text()))


def verify_complete_crp_lock():
    """Check the immutable installed specification and scientific owner sources."""
    from importlib import resources, util
    from matrix_core.protocol_library import load_keymaker_protocol_library
    library = load_keymaker_protocol_library()
    manifest = next(m for m in library.manifests if m.protocol_id == PROTOCOL_ID)
    prefix = 'Implementation lock SHA-256: '
    pins = [gate[len(prefix):] for gate in manifest.payload['gates'] if gate.startswith(prefix)]
    raw = resources.files('matrix_core').joinpath('data/complete_crp_v1.lock.json').read_bytes()
    if len(pins) != 1 or hashlib.sha256(raw).hexdigest() != pins[0]:
        raise RuntimeError('complete CRP implementation lock differs from frozen protocol')
    lock = json.loads(raw)
    for module, expected in lock['modules'].items():
        spec = util.find_spec(module)
        if spec is None or spec.origin is None or hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'complete CRP scientific owner differs from immutable v1: {module}')
    return lock


def sam_crp_from_frozen_miller(normal_form, *, reference, basis_id, mode_ids,
        physical_open_threshold_cm, qualification, evidence, **controls):
    """Evaluate the resident frozen WL Miller observable, preserving its gates.

    The caller supplies the local normal form and the existing action/sampling
    controls. Statistical completion and its error bounds remain the upstream
    owner's responsibility; this adapter never extends a local bath silently.
    """
    from .advanced_tunneling import miller_hdc_frozen_observables
    if normal_form.field.basis_id != basis_id or len(mode_ids) != len(normal_form.field.signed_frequencies_cm) - 1:
        raise ValueError('Miller normal form must share basis and complete bound SAM inventory')
    result = miller_hdc_frozen_observables(normal_form, **controls)
    flux = MicrocanonicalFlux.from_miller(result, reference=reference, included_sectors=('SAM',))
    return dict(energy_reference=reference, basis_id=basis_id, mode_ids=list(mode_ids),
        method='sctst', evidence=dict(evidence), qualification=dict(qualification),
        already_included_sectors=['SAM'], path_degeneracy_included=False, energy_cm=flux.energy_cm.tolist(),
        crp=flux.crp.tolist(), physical_open_threshold_cm=physical_open_threshold_cm)
