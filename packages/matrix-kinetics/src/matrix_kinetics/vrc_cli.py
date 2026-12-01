"""Run canonical or energy/total-J VRC integration from JSON."""
import argparse
from dataclasses import asdict, is_dataclass
from copy import copy
import json
from pathlib import Path

from .vrc_tst import CanonicalVRC, PivotFacet, PlaneFacet, RigidFragment
from .vrc_workflow import ZaffInteraction, check_rigid_motion_invariance


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value,'tolist'):
        return value.tolist()
    return value


def _explicit_facet(specification):
    spec = dict(specification)
    kind = spec.pop('kind', 'sphere')
    if kind == 'plane':
        return PlaneFacet(**spec)
    if kind == 'sphere':
        return PivotFacet(**spec)
    raise ValueError('explicit VRC facets must be spheres or planes')


def _recrossing_report(engine, potential, report, surfaces, temperatures, controls, *, atom_order=None):
    from .vrc_dynamics import canonical_recrossing, recrossing_evaluator

    evaluator = recrossing_evaluator(potential, atom_order=atom_order)
    refinement = report.get('pivot_refinement')
    runs = []
    for i, temperature in enumerate(temperatures):
        selected = report['selected_indices'][i]
        dynamics_engine = engine
        facets = surfaces[selected] if refinement is None else refinement['runs'][i]['selected'][2]
        if refinement is not None:
            dynamics_engine = copy(engine)
            dynamics_engine.domain_partition = refinement['runs'][i]['selected_partition']
        options = dict(controls)
        options['seed'] = options.get('seed', 0) + i
        runs.append(canonical_recrossing(dynamics_engine, facets, temperature, evaluator, **options))
    rate_runs = list(zip(report['rates_cm3_molecule_s'], runs, strict=True))
    harmonic = controls.get('internal_hessians_hartree_bohr2') is not None
    return dict(runs=runs, corrected_rates_cm3_molecule_s=[
        float(k*row.plateau) if row.converged and not harmonic else None for k, row in rate_runs],
        channel_rate_contributions_cm3_molecule_s={
            channel: [float(k*row.channels[channel]['plateau']) if row.channels[channel]['converged'] and not harmonic else None
                      for k, row in rate_runs] for channel in runs[0].channels},
        scope=('factorized classical thermal launch on rigid-flux poses' if harmonic
               else 'canonical rigid-fragment flux-side transmission'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--export-contact-crp', action='store_true',
                        help='include total and per-contact CRP arrays (replicate, j, energy_cm) '
                             'for energy-total-J with declared ORACLE/SMITH reaction contacts')
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    if request.get('schema') != 'matrix.vrc.request.v1':
        raise ValueError('expected matrix.vrc.request.v1')
    base = args.request.resolve().parent
    kind=request.get('potential_kind','native-zaff')
    if kind=='native-zaff':
        potential = ZaffInteraction.from_artifact(base/request['zaff_artifact'],
            separated_energy_hartree=request['separated_energy_hartree'],
            energy_zero_provenance=request['energy_zero_provenance'])
    elif kind=='interfragment-inverse-power':
        from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
        potential=InterfragmentInversePower.from_dict(json.loads((base/request['zaff_artifact']).read_text()))
        if request['separated_energy_hartree']!=0 or not request['energy_zero_provenance']:
            raise ValueError('inverse-power interaction has a declared zero separated limit')
    else:
        raise ValueError('unsupported VRC potential kind')
    flux_mode=request.get('flux_mode','canonical')
    if flux_mode not in ('canonical','energy-total-J'):
        raise ValueError('unknown VRC flux mode')
    mode = request.get('coordinate_mode', 'automatic-oracle-smith')
    if args.export_contact_crp and (flux_mode != 'energy-total-J'
            or mode != 'automatic-oracle-smith' or 'reaction_contacts' not in request):
        parser.error('--export-contact-crp requires energy-total-J with declared ORACLE/SMITH reaction contacts')
    pivot_controls = request.get('pivot_refinement', {})
    if not isinstance(pivot_controls, dict):
        raise ValueError('pivot refinement is automatic; provide only numerical controls')
    engine_settings = dict(cache_directory=base/request['cache_directory'],
                           batch_size=request.get('batch_size', 256),workers=request.get('workers',1),
                           evaluator_thread_safe=request.get('evaluator_thread_safe',False))
    surface_region = request.get('surface_region', 'union')
    if mode == 'automatic-oracle-smith' and surface_region != 'union':
        raise ValueError('automatic contact families use the union of contact interiors')
    engine_settings['surface_region'] = surface_region
    if 'capture_normalization' in request:
        from .vrc_normalization import CaptureNormalization
        engine_settings['normalization'] = CaptureNormalization(**request['capture_normalization'])
    dynamics = request.get('dynamic_recrossing')
    if dynamics is not None and (not isinstance(dynamics, dict) or flux_mode != 'canonical'):
        raise ValueError('dynamic_recrossing requires canonical flux and numerical controls')
    import numpy as np
    relaxation = request.get('fragment_relaxation', 'rigid')
    shape_amplitudes = request.get('angular_shape_amplitudes', ())
    if relaxation not in ('rigid', 'energy-only', 'induced'):
        raise ValueError('fragment_relaxation must be rigid, energy-only or induced')
    if relaxation != 'rigid' and (kind != 'native-zaff' or mode != 'automatic-oracle-smith'):
        raise ValueError('fragment relaxation requires an automatic molecular ZAFF surface')
    if shape_amplitudes and (mode != 'automatic-oracle-smith' or flux_mode != 'energy-total-J'):
        raise ValueError('angular shapes require automatic energy- and J-resolved capture')
    if mode == 'automatic-oracle-smith':
        from matrix_chem import read_oracle_sonic_contract, read_molecular_symmetry
        from matrix_smith import read_gic_definition_from_xyzin
        from .vrc_coordinates import compile_oracle_smith_surfaces
        source = base/request['coordinate_file']
        contract = read_oracle_sonic_contract(source)
        reaction_contacts = None
        if 'reaction_contacts' in request:
            from matrix_oracle import reaction_contacts_from_request
            reaction_contacts = reaction_contacts_from_request(contract, request['reaction_contacts'])
        binding = compile_oracle_smith_surfaces(contract,
            read_gic_definition_from_xyzin(source), request['masses_amu'],
            request['radii_angstrom'], reaction_contacts=reaction_contacts,
            symmetry_operations=read_molecular_symmetry(source).operations, coordinate_source=source)
        invariance = check_rigid_motion_invariance(potential,
            np.asarray(binding.smith_definition.reference_coordinates_angstrom)[None])
        if relaxation != 'rigid':
            engine_settings['relaxation'] = binding.fragment_relaxation(potential, relaxation)
        engine=binding.engine(potential,potential_id=potential.potential_id,
            rotationally_invariant=request.get('rotationally_invariant',False),**engine_settings)
        surfaces=binding.surfaces
        if flux_mode=='canonical':
            report = binding.search(potential, request['temperatures_kelvin'],
                potential_id=potential.potential_id,
                rotationally_invariant=request.get('rotationally_invariant', False),
                engine_settings=engine_settings, pivot_refinement=pivot_controls,
                **request.get('quadrature', {}))
    elif mode == 'explicit-pivots-reference':
        fragments = [RigidFragment(**f) for f in request['fragments']]
        if len(fragments) != 2:
            raise ValueError('canonical VRC requires two fragments')
        engine = CanonicalVRC(*fragments, potential, potential_id=potential.potential_id,
            rotationally_invariant=request.get('rotationally_invariant', False), **engine_settings)
        surfaces = [tuple(_explicit_facet(p) for p in surface) for surface in request['surfaces']]
        probe = np.concatenate((fragments[0].coordinates_angstrom,
            fragments[1].coordinates_angstrom + [max(p.radius_angstrom for p in surfaces[0]), 0., 0.]))
        invariance = check_rigid_motion_invariance(potential, probe[None])
        if flux_mode=='canonical':
            report = engine.variational_search(surfaces, request['temperatures_kelvin'],
                                              **request.get('quadrature', {}))
    else:
        raise ValueError('unknown VRC coordinate mode')
    interface_options = request.get('domain_interfaces')
    if interface_options is not None and (not isinstance(interface_options, dict)
            or flux_mode != 'energy-total-J' or mode != 'automatic-oracle-smith'
            or reaction_contacts is None or shape_amplitudes or relaxation != 'rigid'):
        raise ValueError('domain interfaces require rigid, spherical, resolved ORACLE/SMITH contacts')
    if flux_mode=='energy-total-J':
        from .vrc_resolved import variational_resolved_flux,thermal_resolved_rate,thermal_resolved_statistics
        options = dict(request.get('resolved_quadrature', {}))
        if mode == 'automatic-oracle-smith' and reaction_contacts is not None:
            options['retain_contact_contributions'] = True
        baseline_count = len(surfaces)
        pivot_proposals = ()
        shape_proposals = ()
        if mode == 'automatic-oracle-smith':
            from .vrc_pivots import refined_capture_family
            surfaces, metadata, pivot_proposals = refined_capture_family(binding, engine,
                request['temperatures_kelvin'], seed=options.get('seed', 0))
            if shape_amplitudes:
                from .vrc_shapes import angular_shape_candidates, angular_shape_directions
                directions = angular_shape_directions(binding.fragments, binding.fragment_atoms,
                                                       binding.symmetry_operations)
                surfaces, metadata, shape_proposals = angular_shape_candidates(
                    surfaces, metadata, directions, shape_amplitudes)
            options.update(surface_metadata=metadata, baseline_surface_count=baseline_count)
        result=variational_resolved_flux(engine,surfaces,request['energy_cm'],request['j'],
            reference=request['energy_reference'],**options)
        from scipy.integrate import trapezoid
        from scipy.constants import Boltzmann
        from .vrc_resolved import CM_J
        selected=np.asarray(result.provenance['selected_surface_indices'])
        boundary=(selected==0)|(selected==baseline_count-1)
        temperatures=np.asarray(request['temperatures_kelvin'],float)
        tails=[];errors=[];boundaries=[]
        for temperature in temperatures:
            weight=np.exp(-result.energy_cm*CM_J/(Boltzmann*temperature))
            total=trapezoid(result.crp.sum(axis=0)*weight,result.energy_cm)
            if total<=0:raise ValueError('no open E,J flux in the supplied domain')
            tails.append(float(trapezoid(result.crp[-min(10,len(result.j)):].sum(axis=0)*weight,result.energy_cm)/total))
            errors.append(float(2*trapezoid(result.standard_error.sum(axis=0)*weight,result.energy_cm)/total))
            boundaries.append(float(trapezoid(np.where(boundary,result.crp,0).sum(axis=0)*weight,result.energy_cm)/total))
        statistics=thermal_resolved_statistics(result,engine.a,engine.b,temperatures)
        errors=(2*statistics['standard_error']/statistics['mean']).tolist()
        tolerance=request.get('relative_tolerance',.01)
        report=dict(schema='matrix.vrc.resolved-result.v1',energy_cm=result.energy_cm.tolist(),
            j=result.j.tolist(),crp=result.crp.tolist(),standard_error=result.standard_error.tolist(),
            provenance=result.provenance,temperatures_kelvin=temperatures.tolist(),
            rates_cm3_molecule_s=thermal_resolved_rate(result,engine.a,engine.b,temperatures).tolist(),
            upper_J_tail_fraction=tails,twice_sampling_error_fraction=errors,
            replicate_rates_cm3_molecule_s=statistics['replicate_rates'].tolist(),
            error_measure='thermal E,J sum inside each independent production replicate',
            boundary_flux_fraction=boundaries,relative_tolerance=tolerance,
            pivot_proposals=pivot_proposals, angular_shape_proposals=shape_proposals,
            converged=bool(max(tails+errors+boundaries)<=tolerance),
            boundary_optima=[v>tolerance for v in boundaries],
            scope='semiclassical total mechanical J; energy/J-grid and domain refinement required')
        if mode == 'automatic-oracle-smith' and reaction_contacts is not None:
            from dataclasses import replace
            partition = binding.domain_partition
            report['domain_partition'] = binding.provenance['domain_partition']
            report['coordinate_construction'] = binding.provenance
            if args.export_contact_crp:
                report['replicate_crp_axes'] = ['replicate', 'j', 'energy_cm']
                report['replicate_crp'] = result.replicate_crp
                report['contact_crp'] = {
                    contact: dict(channel_id=channel, replicate_crp=result.replicate_contact_crp[:, i])
                    for i, (contact, channel) in enumerate(zip(partition.contact_ids, partition.channel_ids, strict=True))
                }
            report['channel_statistics'] = {}
            for channel, rep in partition.aggregate(result.replicate_contact_crp, axis=1).items():
                stats = thermal_resolved_statistics(replace(result, crp=rep.mean(axis=0),
                    replicate_crp=rep), engine.a, engine.b, temperatures)
                report['channel_statistics'][channel] = dict(
                    rates_cm3_molecule_s=stats['mean'],
                    standard_errors_cm3_molecule_s=stats['standard_error'],
                    replicate_rates_cm3_molecule_s=stats['replicate_rates'])
        if interface_options is not None:
            from .vrc_interfaces import interface_quadrature_controls, variational_domain_interfaces
            controls = interface_quadrature_controls(interface_options, options, min(request['radii_angstrom']))
            report['domain_interfaces'] = variational_domain_interfaces(engine, surfaces, result,
                surface_metadata=options.get('surface_metadata'), **controls)
    if mode == 'explicit-pivots-reference':
        report['surface_region'] = surface_region
        report['surface_definitions'] = [
            [dict(asdict(facet), kind='plane' if isinstance(facet, PlaneFacet) else 'sphere')
             for facet in surface] for surface in surfaces]
    if engine.normalization is not None:
        report['capture_normalization'] = engine.normalization.to_dict()
    if dynamics is not None:
        atom_order = (np.array(binding.fragment_atoms[0]+binding.fragment_atoms[1])-1
                      if mode == 'automatic-oracle-smith' else None)
        report['dynamic_recrossing'] = _recrossing_report(
            engine, potential, report, surfaces, request['temperatures_kelvin'], dynamics,
            atom_order=atom_order)
        report['converged'] &= all(row.converged for row in report['dynamic_recrossing']['runs'])
    report['rigid_motion_check'] = invariance
    report['long_range_description'] = request['long_range_description']
    from matrix_core import atomic_json_write
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(args.output, _jsonable(report), allow_nan=False)
    return 0 if report['converged'] and not any(report['boundary_optima']) else 2


if __name__ == '__main__':
    raise SystemExit(main())
