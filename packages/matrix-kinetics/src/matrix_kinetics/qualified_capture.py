"""Restartable capture quadratures on a qualified complete interaction.

The established VRC owners supply geometry, kinetic factors, statistical
measures and surface selection. This entry point binds their numerical work
to the exact field and coordinate artifacts used in qualification.
"""
from dataclasses import asdict,is_dataclass,replace
import hashlib,json,logging,socket
from pathlib import Path
import numpy as np


def _json(value):
    if is_dataclass(value):return asdict(value)
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def _qualified_surface_radii(values, record):
    radii=np.asarray(values,float)
    lower=max((min(p['response']['radii']) for p in record.get('contact_scan_patches',[])),default=0.)
    if (radii.ndim!=1 or len(radii)<2 or not np.all(np.isfinite(radii))
            or np.any(np.diff(radii)<=0) or radii[0]<=0 or radii[0]<lower-1e-10):
        raise ValueError('ordered positive contact radii within the acquired field interval required')
    return radii


def _process_surface_map(function, items, *, workers):
    """Use isolated processes for independent surface integrals, in input order."""
    from joblib import Parallel, delayed
    return Parallel(n_jobs=workers, backend='loky')(
        delayed(function)(index) for index in items)


def _append_refined_surfaces(radial, refined, metadata, proposals, baseline_count):
    """Retain the radius family and its indices when adding pivot proposals."""
    radial, refined = tuple(radial), tuple(refined)
    if radial[:baseline_count] != refined[:baseline_count]:
        raise ValueError('radius and pivot families require the same baseline surfaces')
    metadata = (None,)*len(refined) if metadata is None else tuple(metadata)
    if len(metadata) != len(refined) or len(proposals) != len(refined)-baseline_count:
        raise ValueError('refined surface metadata and proposals must remain aligned')
    surfaces, owners, accepted = list(radial), [None]*len(radial), []
    for surface, owner, proposal in zip(refined[baseline_count:],
            metadata[baseline_count:], proposals, strict=True):
        if surface not in surfaces:
            surfaces.append(surface)
            owners.append(owner)
            accepted.append(proposal)
    return tuple(surfaces), tuple(owners), tuple(accepted)


def run_qualified_capture(request_path):
    from matrix_architect.capture_protocol import load_qualified_capture_field
    from matrix_architect.capture_generation import (
        verify_capture_electronic_domain, verify_capture_validation_set,
    )
    from matrix_architect.capture_batch import capture_descriptors
    from matrix_architect.positive_completion import ForceCompatibleLowerEnvelope
    from matrix_chem import read_oracle_sonic_contract, read_molecular_symmetry
    from matrix_smith import read_gic_definition_from_xyzin
    from . import compile_oracle_smith_surfaces
    from .vrc_resolved import variational_resolved_flux,thermal_resolved_statistics,_checkpointed_surface_flux
    source=Path(request_path).resolve();request=json.loads(source.read_text())
    if request.get('schema')!='matrix.bane.qualified_capture_request.v1':raise ValueError('unsupported qualified capture request')
    refinement=request.get('pivot_refinement', {})
    if not isinstance(refinement, dict):
        raise ValueError('pivot refinement is automatic; provide only numerical controls')
    refine_resolved = request.get('refine_resolved_pivots', True)
    if type(refine_resolved) is not bool:
        raise ValueError('resolved pivot refinement must be a boolean')
    independent_radii = request.get('independent_contact_radii_angstrom')
    if independent_radii is not None and (request['mode'] != 'resolved'
            or 'reaction_contacts' not in request):
        raise ValueError('independent contact radii require resolved reaction contacts')
    shape_amplitudes = request.get('angular_shape_amplitudes', ())
    interface_options = request.get('domain_interfaces')
    if interface_options is not None and (not isinstance(interface_options, dict)
            or request['mode'] not in ('resolved', 'fixed_resolved')
            or 'reaction_contacts' not in request or shape_amplitudes):
        raise ValueError('domain interfaces require spherical resolved reaction contacts')
    if shape_amplitudes and request['mode'] != 'resolved':
        raise ValueError('angular shape trials require the resolved variational mode')
    if socket.getfqdn().lower()!=request['compute_host'].lower():raise ValueError('verified declared compute host required')
    def path(name):
        value=Path(request[name]);return value if value.is_absolute()else source.parent/value
    if not {'model','qualification','coordinate_file'} <= set(request['input_sha256']):
        raise ValueError('all scientific capture inputs require a frozen digest')
    if 'reaction_contacts' in request and 'reaction_contacts' not in request['input_sha256']:
        raise ValueError('reaction contacts require a frozen digest')
    if 'reaction_contacts' in request and ('reaction_domain_qualification' not in request
            or 'reaction_domain_qualification' not in request['input_sha256']):
        raise ValueError('reaction-complete capture requires its own frozen domain qualification')
    if 'reaction_contacts' not in request and (
            'complete_field_validation' not in request
            or 'complete_field_validation' not in request['input_sha256']):
        raise ValueError('capture requires its frozen complete-field E/G validation set')
    implementation=hashlib.sha256()
    for name in ('qualified_capture.py','vrc_resolved.py','vrc_tst.py','vrc_coordinates.py','vrc_domains.py'):
        implementation.update(name.encode()+b'\0'+Path(__file__).with_name(name).read_bytes())
    normalization = None
    if 'capture_normalization' in request:
        from .vrc_normalization import CaptureNormalization
        normalization = CaptureNormalization(**request['capture_normalization'])
        implementation.update(Path(__file__).with_name('vrc_normalization.py').read_bytes())
    integration_id=implementation.hexdigest()
    if request['mode'] != 'fixed_resolved':
        from matrix_oracle import capture_electronic_sites
        implementation.update(Path(__file__).with_name('vrc_pivots.py').read_bytes())
        implementation.update(Path(capture_electronic_sites.__file__).read_bytes())
        integration_id=implementation.hexdigest()
    if shape_amplitudes:
        implementation.update(Path(__file__).with_name('vrc_shapes.py').read_bytes())
        integration_id=implementation.hexdigest()
    if interface_options is not None:
        implementation.update(Path(__file__).with_name('vrc_interfaces.py').read_bytes())
        integration_id=implementation.hexdigest()
    if independent_radii is not None:
        implementation.update(Path(__file__).with_name('vrc_contact_radii.py').read_bytes())
        integration_id=implementation.hexdigest()
    if 'enclosed_configurations' in request and 'enclosed_configurations' not in request['input_sha256']:
        raise ValueError('enclosed configurations require a frozen digest')
    if 'basin_census' in request and ('basin_census' not in request['input_sha256']
            or 'enclosed_configurations' not in request):
        raise ValueError('basin-guided capture requires frozen census and enclosure inputs')
    for key,digest in request['input_sha256'].items():
        if hashlib.sha256(path(key).read_bytes()).hexdigest()!=digest:raise ValueError('changed capture input: '+key)
    field,qualification=load_qualified_capture_field(path('model'),path('qualification'))
    if 'reaction_contacts' not in request:
        verify_capture_validation_set(json.loads(path('complete_field_validation').read_text()),
            model_sha256=request['input_sha256']['model'])
    radii=_qualified_surface_radii(request['radii_angstrom'],field.record)
    contract=read_oracle_sonic_contract(path('coordinate_file'))
    reaction_contacts=None
    if 'reaction_contacts' in request:
        from matrix_oracle import reaction_contacts_from_request
        reaction_contacts=reaction_contacts_from_request(contract,json.loads(path('reaction_contacts').read_text()))
    binding=compile_oracle_smith_surfaces(contract,
        read_gic_definition_from_xyzin(path('coordinate_file')),request['masses_amu'],radii,
        reaction_contacts=reaction_contacts, symmetry_operations=read_molecular_symmetry(path('coordinate_file')).operations, coordinate_source=path('coordinate_file'))
    enclosed_poses=None
    if 'enclosed_configurations' in request:
        from .vrc_enclosure import enclosed_capture_poses,capture_surface_encloses
        enclosure_geometries=json.loads(path('enclosed_configurations').read_text())
        if 'basin_census' in request:
            census=json.loads(path('basin_census').read_text())
            if (census.get('potential_id')!=field.potential_id or not census.get('basins')
                    or any(not row.get('accepted') or row['gradient_max']>1e-6
                           or not any(np.allclose(row['geometry_angstrom'],g,rtol=0,atol=1e-10)
                                      for g in enclosure_geometries)
                           for row in census['basins'])):
                raise ValueError('enclosure must contain every certified basin of this field')
        enclosed_poses=enclosed_capture_poses(binding,enclosure_geometries)
        if any(not capture_surface_encloses(surface,enclosed_poses) for surface in binding.surfaces):
            raise ValueError('baseline capture surfaces must enclose every declared basin')
        implementation.update(Path(__file__).with_name('vrc_enclosure.py').read_bytes())
        integration_id=implementation.hexdigest()
    inner_certificate = None
    if request.get('require_inner_radius_saturation', False):
        if (request['mode'] != 'resolved' or independent_radii is None
                or enclosed_poses is None or refine_resolved or shape_amplitudes
                or interface_options is not None):
            raise ValueError('inner saturation requires fixed spherical pivots, independent radii and enclosed basins')
        from .vrc_radial_closure import certify_inner_radius_saturation
        inner_certificate = certify_inner_radius_saturation(
            binding, independent_radii, enclosed_coordinates=enclosure_geometries)
        if not inner_certificate['inner_saturation_proved']:
            raise ValueError('inner-radius saturation is not certified for this surface family')
        implementation.update(Path(__file__).with_name('vrc_radial_closure.py').read_bytes())
        integration_id=implementation.hexdigest()
    if reaction_contacts is not None:
        evidence=json.loads(path('reaction_domain_qualification').read_text())
        if (evidence.get('schema')!='matrix.vrc.acquired-reaction-domain-audit.v1'
                or not evidence.get('domain_extension_checks_pass')
                or evidence.get('potential_id')!=field.potential_id
                or evidence.get('coordinate_id')!=binding.coordinate_id
                or any(evidence.get('input_sha256',{}).get(key)!=request['input_sha256'][key]
                       for key in ('model','qualification','coordinate_file','reaction_contacts'))):
            raise ValueError('reaction-domain qualification does not bind this field and surface family')
        screened={(row['surface'],row['facet'],row['radius_angstrom'])
                  for row in evidence['surface_support']['facets']}
        required={(i,j,facet.radius_angstrom) for i,surface in enumerate(binding.surfaces)
                  for j,facet in enumerate(surface)}
        if screened!=required or not evidence['surface_support'].get('surface_support_pass'):
            raise ValueError('reaction-domain qualification must screen the exact surface radii')
        required_radii = {}
        for sample in binding.surfaces:
            for channel, facet in zip(binding.domain_partition.channel_ids, sample, strict=True):
                required_radii.setdefault(channel, []).append(facet.radius_angstrom)
        verify_capture_electronic_domain(evidence.get('electronic_coverage'),
            model_sha256=request['input_sha256']['model'],
            qualification_sha256=request['input_sha256']['qualification'],
            coordinate_id=binding.coordinate_id, required_radii=required_radii)
    output=path('output');output.mkdir(parents=True,exist_ok=True)
    request_id=hashlib.sha256(source.read_bytes()).hexdigest()
    previous=output/'run_request.json'
    if previous.exists()and hashlib.sha256(previous.read_bytes()).hexdigest()!=request_id:raise ValueError('do not overwrite a different capture request')
    previous.write_bytes(source.read_bytes())
    completed=output/'result.json'
    if completed.exists():
        result=json.loads(completed.read_text())
        if result.get('request_sha256')!=request_id or result['potential_id']!=field.potential_id or result.get('quadrature_implementation_sha256')!=integration_id:raise ValueError('changed completed capture run')
        return result
    options=request['engine'];cache=path('checkpoint_directory');cache.mkdir(parents=True,exist_ok=True)
    surface_processes = options.get('surface_processes', 1)
    if type(surface_processes) is not int or surface_processes < 1:
        raise ValueError('positive integer surface_processes required')
    if surface_processes > 1 and request['mode'] != 'resolved':
        raise ValueError('surface processes require resolved variational capture')
    engine=binding.engine(field,potential_id=field.potential_id,rotationally_invariant=True,
        batch_size=options['batch_size'],workers=options['workers'],evaluator_thread_safe=True,
        cache_directory=cache/'energies',normalization=normalization)
    prior=ForceCompatibleLowerEnvelope.from_dict(field.record['shape_reference'])
    # Only the screening observable is offset by its declared local prior.
    # The actual flux always integrates the original scalar potential.
    checker=binding.engine(lambda x:field(x)-(prior.values(capture_descriptors(x,field.record)[0])-prior.floor),
        potential_id=field.potential_id,rotationally_invariant=True,batch_size=options['batch_size'],
        workers=options['workers'],evaluator_thread_safe=True)
    trial_checks = {}
    from copy import copy
    trial_checker = copy(checker)
    trial_checker.domain_partition = None
    trial_checker._memory = {}
    lower=max((min(p['response']['radii']) for p in field.record.get('contact_scan_patches',[])),default=0.)
    def trial_support(facets):
        if enclosed_poses is not None and not capture_surface_encloses(facets,enclosed_poses):
            return False
        if min(f.minimum_radius_angstrom for f in facets) < lower - 1e-10:
            return False
        if facets not in trial_checks:
            trial_checks[facets]=trial_checker.check_surface_support([facets],minimum_energy_hartree=prior.floor+1e-4,
                energy_tolerance_hartree=1e-4,**request['support_check'])['surface_support_pass']
            trial_checker._memory.clear()
        return trial_checks[facets]
    support_path=output/'surface_support.json'
    if support_path.exists():support=json.loads(support_path.read_text())
    else:
        support=checker.check_surface_support(binding.surfaces,minimum_energy_hartree=prior.floor+1e-4,
            energy_tolerance_hartree=1e-4,**request['support_check'])
        support_path.write_text(json.dumps(support,indent=2))
    if not support['surface_support_pass']:raise ValueError('declared dividing surfaces fail field-support screening')
    temperatures=request['temperatures_kelvin'];mode=request['mode'];settings=request['quadrature']
    report=dict(schema='matrix.bane.qualified_capture_result.v1',mode=mode,request_sha256=request_id,
        potential_id=field.potential_id,implementation_id=field.implementation_id,quadrature_implementation_sha256=integration_id,
        qualification_sha256=hashlib.sha256(path('qualification').read_bytes()).hexdigest(),
        candidate_distances_angstrom=radii.tolist(),temperatures_K=temperatures,
        coordinate_provenance=binding.provenance,surface_support_pass=True,new_electronic_jobs=0,
        quantity='rigid-fragment entrance capture, not product formation',
        reference=request['energy_reference'],internal_vibrational_states_included=False)
    if enclosed_poses is not None:
        report['enclosure']=dict(configuration_count=len(enclosed_poses[0]),
            input_sha256=request['input_sha256']['enclosed_configurations'],
            all_baseline_and_trial_surfaces_checked=True)
    if normalization is None:
        report['electronic_factor'] = 1
    else:
        report['capture_normalization'] = normalization.to_dict()
    if mode=='canonical':
        result=binding.search(field,temperatures,potential_id=field.potential_id,
            rotationally_invariant=True,engine_settings=dict(batch_size=options['batch_size'],
                workers=options['workers'],evaluator_thread_safe=True,cache_directory=cache/'energies',
                normalization=normalization),
            pivot_refinement=refinement,refinement_support=trial_support,**settings)
        report.update(result);report['pilot']=[asdict(v)for v in result['pilot']]
        report['production']={str(k):asdict(v)for k,v in result['production'].items()}
    elif mode in ('resolved','fixed_resolved'):
        energy=np.arange(*request['energy_grid_cm']);j=np.arange(*request['J_grid']);kw=dict(reference=request['energy_reference'],
            checkpoint_directory=cache/'resolved_surfaces',retain_contact_contributions=True,**settings)
        if mode=='resolved':
            from .vrc_pivots import refined_capture_family
            if refine_resolved:
                surfaces, metadata, proposals = refined_capture_family(binding, engine, temperatures,
                    seed=settings.get('seed', 0), support=trial_support, refinement_controls=refinement)
            else:
                surfaces, metadata, proposals = binding.surfaces, None, ()
            surface_labels = [*radii, *(f'refined-{i+1}' for i in range(len(proposals)))]
            independent_audit = None
            if independent_radii is not None:
                from .vrc_contact_radii import independent_radius_candidates
                trial_grid = _qualified_surface_radii(independent_radii, field.record)
                required = {channel: trial_grid.tolist() for channel in binding.domain_partition.channel_ids}
                verify_capture_electronic_domain(evidence.get('electronic_coverage'),
                    model_sha256=request['input_sha256']['model'],
                    qualification_sha256=request['input_sha256']['qualification'],
                    coordinate_id=binding.coordinate_id, required_radii=required)
                enclosed = (json.loads(path('enclosed_configurations').read_text())
                            if 'enclosed_configurations' in request else None)
                radial_surfaces, independent_audit = independent_radius_candidates(binding, trial_grid,
                    support=trial_support, enclosed_coordinates=enclosed)
                surfaces, metadata, proposals = _append_refined_surfaces(radial_surfaces,
                    surfaces, metadata, proposals, len(binding.surfaces))
                surface_labels = [*radii, *('radii-'+','.join(f'{f.radius_angstrom:g}' for f in surface)
                    for surface in radial_surfaces[len(binding.surfaces):]),
                    *(f'refined-{i+1}' for i in range(len(proposals)))]
                report['independent_contact_radii'] = independent_audit
                if inner_certificate is not None:
                    report['inner_radius_saturation'] = inner_certificate
                (output/'independent_radius_support.json').write_text(json.dumps(independent_audit,indent=2))
            report['pivot_proposals']=proposals
            report['resolved_surface_labels']=surface_labels
            shape_proposals = ()
            if shape_amplitudes:
                from .vrc_shapes import angular_shape_candidates, angular_shape_directions
                directions = angular_shape_directions(binding.fragments, binding.fragment_atoms,
                                                       binding.symmetry_operations)
                surfaces, metadata, shape_proposals = angular_shape_candidates(
                    surfaces, metadata, directions, shape_amplitudes, support=trial_support)
                report['angular_shape_proposals'] = shape_proposals
            surface_map = None
            if surface_processes > 1:
                from functools import partial
                # Process-level parallelism owns the surfaces; avoid nested pools.
                engine.workers = 1
                surface_map = partial(_process_surface_map, workers=surface_processes)
                report['surface_execution'] = dict(processes=surface_processes,
                    threads_per_process=1, backend='joblib-loky')
            result=variational_resolved_flux(engine,surfaces,energy,j,surface_metadata=metadata,
                baseline_surface_count=len(binding.surfaces),surface_map=surface_map,**kw)
        else:
            kw.pop('include_separated_asymptote',None)
            result=_checkpointed_surface_flux(engine,binding.surfaces[request['fixed_surface_index']],energy,j,**kw)
        if interface_options is not None:
            from .vrc_interfaces import (frozen_capture_coverage, interface_quadrature_controls,
                resolved_domain_interfaces, variational_domain_interfaces)
            controls = interface_quadrature_controls(interface_options, settings, min(radii))
            controls['coverage'] = frozen_capture_coverage(binding, field)
            if mode == 'resolved':
                report['domain_interfaces'] = variational_domain_interfaces(engine, surfaces, result,
                    surface_metadata=metadata, **controls)
            else:
                report['domain_interfaces'] = resolved_domain_interfaces(engine,
                    binding.surfaces[request['fixed_surface_index']], result, **controls)
        np.savez_compressed(output/'resolved.npz',energy_cm=result.energy_cm,j=result.j,crp=result.crp,
            standard_error=result.standard_error,replicate_crp=result.replicate_crp,
            replicate_contact_crp=result.replicate_contact_crp)
        stats=thermal_resolved_statistics(result,*binding.fragments,temperatures)
        contacts=[]
        for contact in range(result.replicate_contact_crp.shape[1]):
            rep=result.replicate_contact_crp[:,contact]
            contacts.append(thermal_resolved_statistics(replace(result,crp=rep.mean(0),replicate_crp=rep),*binding.fragments,temperatures))
        if not np.allclose(sum(v['mean']for v in contacts),stats['mean'],rtol=1e-11,atol=1e-30):raise ValueError('contact counts do not sum to total capture')
        report.update(rates_cm3_molecule_s=stats['mean'],standard_error=stats['standard_error'],
            replicate_rates=stats['replicate_rates'],contact_statistics=contacts,provenance=result.provenance,
            energy_grid_cm=request['energy_grid_cm'],J_grid=request['J_grid'],quadrature=settings)
        if reaction_contacts is not None:
            report['channel_statistics']={}
            for channel,rep in binding.domain_partition.aggregate(result.replicate_contact_crp,axis=1).items():
                values=thermal_resolved_statistics(replace(result,crp=rep.mean(0),replicate_crp=rep),*binding.fragments,temperatures)
                report['channel_statistics'][channel]=dict(rates_cm3_molecule_s=values['mean'],
                    standard_errors_cm3_molecule_s=values['standard_error'],
                    replicate_rates_cm3_molecule_s=values['replicate_rates'])
        if mode=='resolved':
            selected=np.asarray(result.provenance['selected_surface_indices'])
            contributions={}
            labels = list(surface_labels)
            labels.extend(f'shaped-{i+1}' for i in range(len(surfaces)-len(labels)))
            if result.provenance['include_separated_asymptote']:
                labels.append('separated')
            for i,radius in enumerate(labels):
                mask=selected==i;rep=result.replicate_crp*mask[None]
                contributions[str(radius)]=thermal_resolved_statistics(replace(result,crp=rep.mean(0),replicate_crp=rep),*binding.fragments,temperatures)['mean']
            report['surface_thermal_contributions']=contributions
    else:raise ValueError('supported modes are canonical, resolved and fixed_resolved')
    if reaction_contacts is not None:
        report['domain_partition']=binding.provenance['domain_partition']
    report['numerical_convergence_assessed']=False
    completed.write_text(json.dumps(report,indent=2,default=_json)+'\n')
    return json.loads(completed.read_text())


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('request',type=Path)
    args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    result=run_qualified_capture(args.request)
    print(json.dumps({k:result[k]for k in ('mode','rates_cm3_molecule_s','potential_id')if k in result},indent=2))


if __name__=='__main__':main()
