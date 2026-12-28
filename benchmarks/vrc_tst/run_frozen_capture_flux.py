"""Integrate a parity-checked electronic field with existing VRC owners.

No fitting, new attachment perception or electronic acquisition is performed.
Canonical and E,J-resolved outputs remain distinct observables.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import socket

import numpy as np


def run(args):
    if socket.getfqdn().lower() != args.host.lower():
        raise ValueError('production host differs from declared compute host')
    from matrix_architect.capture_batch import FrozenCaptureInteraction
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_kinetics.vrc_workflow import check_rigid_motion_invariance
    record = json.loads(args.model.read_text())
    field = FrozenCaptureInteraction(record)
    parity = json.loads(args.parity.read_text())
    qualification = json.loads(Path(parity['qualification_source']).read_text())
    semantic = hashlib.sha256(json.dumps(record['residual'], sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    if (parity['potential_id'] != field.potential_id
            or parity['energy_parity_max_hartree'] > 1.e-10
            or not qualification['physical_field_qualified']
            or qualification.get('potential_id') != field.potential_id
            or qualification.get('implementation_id') != field.implementation_id
            or semantic != qualification['model_semantic_sha256']):
        raise ValueError('field identity, energy parity and physical checks required')
    request = json.loads(args.request.read_text())
    radii = request.get('candidate_distances_angstrom',
        [2.5, 3., 3.5, 4., 4.5, 5., 5.5, 6., 7., 8., 10., 12., 16., 24.])
    binding = compile_oracle_smith_surfaces(
        read_oracle_sonic_contract(request['coordinate_file']),
        read_gic_definition_from_xyzin(request['coordinate_file']),
        request['masses_amu'], radii)
    check_rigid_motion_invariance(field, np.concatenate(
        [v.coordinates_angstrom for v in binding.fragments])[None])
    args.output.mkdir(parents=True, exist_ok=False)
    engine = binding.engine(field, potential_id=field.potential_id,
        rotationally_invariant=True, batch_size=1024, workers=2, evaluator_thread_safe=True,
        cache_directory=args.cache or args.output/'samples')
    temperature = [200., 300., 500.]
    provenance = dict(host=socket.getfqdn(), potential_id=field.potential_id,
        temperatures_K=temperature, candidate_distances_angstrom=radii,
        coordinate_provenance=binding.provenance, new_electronic_jobs=0,
        rate_targets_used_for_fitting=False, capture_not_product_rate=True)
    (args.output/'request.json').write_text(json.dumps(provenance, indent=2))
    # A fit qualified on observations and a few radial paths is not yet
    # qualified on the actual angular support of a capture quadrature.
    support = engine.check_surface_support(binding.surfaces,
        minimum_energy_hartree=qualification['minimum_retained_energy_hartree'],
        energy_tolerance_hartree=1.e-4, seed=9327, power=10)
    shape_pass = support['surface_support_pass']
    (args.output/'surface_support.json').write_text(json.dumps(support, indent=2))
    if not shape_pass and not args.diagnostic:
        (args.output/'result.json').write_text(json.dumps(dict(provenance,
            production_qualified=False, rate_reported=False,
            reason='surface-wide shape check failed; energy is not clipped'), indent=2))
        print('Surface-wide shape check failed; no production rate reported.', flush=True)
        return
    if args.resolved:
        from matrix_kinetics.vrc_resolved import variational_resolved_flux, thermal_resolved_statistics
        energy = np.arange(0., 12000.+args.step, args.step)
        j = np.arange(args.jmax+1)
        result = variational_resolved_flux(engine, binding.surfaces, energy, j,
            reference=args.reference, seed=393616,
            power=args.power, replicates=4, shell_order=3, include_separated_asymptote=True,
            angular_sampling='balanced-inertia')
        rates = thermal_resolved_statistics(result, *binding.fragments, temperature)
        np.savez_compressed(args.output/'resolved.npz', energy_cm=energy, j=j,
            crp=result.crp, standard_error=result.standard_error,
            replicate_crp=result.replicate_crp)
        report = dict(provenance, mode='resolved', provenance=result.provenance,
            rates_cm3_molecule_s=rates['mean'].tolist(),
            standard_error=rates['standard_error'].tolist(),
            step_cm=args.step, Jmax=args.jmax, power=args.power,
            numerical_convergence_assessed=False)
    else:
        result = engine.variational_search(binding.surfaces, temperature, seed=393616,
            min_power=8, max_power=args.pilot_max_power, replicates=4, relative_tolerance=.02,
            production_settings=dict(min_power=10, max_power=args.max_power, relative_tolerance=.01))
        report = dict(provenance, **result, mode='canonical')
        report['pilot'] = [asdict(v) for v in result['pilot']]
        report['production'] = {str(k):asdict(v) for k, v in result['production'].items()}
    report['surface_support_pass'] = shape_pass
    report['diagnostic_only'] = bool(args.diagnostic)
    report['production_qualified'] = bool(shape_pass and not args.diagnostic
        and report.get('converged', False))
    def convert(value):
        if isinstance(value, np.ndarray):return value.tolist()
        if isinstance(value, np.generic):return value.item()
        raise TypeError(type(value).__name__)
    (args.output/'result.json').write_text(json.dumps(report, indent=2, default=convert))
    print(json.dumps({k:v for k,v in report.items() if k in
        ('mode', 'rates_cm3_molecule_s', 'converged', 'standard_error', 'selected_indices')},
        default=convert), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'parity', 'request', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--host', required=True)
    p.add_argument('--reference', default='rigid-electronic-separated-fragment-zero')
    p.add_argument('--resolved', action='store_true')
    p.add_argument('--diagnostic', action='store_true', help='retain unqualified numerical diagnostics')
    p.add_argument('--power', type=int, default=10)
    p.add_argument('--step', type=float, default=20.)
    p.add_argument('--jmax', type=int, default=300)
    p.add_argument('--max-power',type=int,default=16)
    p.add_argument('--pilot-max-power',type=int,default=14)
    p.add_argument('--cache',type=Path)
    run(p.parse_args())
