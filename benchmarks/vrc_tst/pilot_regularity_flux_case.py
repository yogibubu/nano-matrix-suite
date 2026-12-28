"""Native paired canonical pilot on frozen surfaces; never a QM accuracy certificate."""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from two_molecular_reactions import host_identity


def surface_points(identity, index, replicate, facet_count):
    """Native uniform poses, optionally with fixed equal counts per facet."""
    from scipy.stats import qmc

    strata = identity.get('stratified_surfaces', {})
    power = strata.get(str(index))
    if power is None:
        return qmc.Sobol(6, scramble=True, seed=identity['seed']+replicate).random_base2(identity['power'])
    points = []
    for facet in range(facet_count):
        seed = np.random.SeedSequence([identity['seed'], index, replicate, facet, 4511])
        pose = qmc.Sobol(5, scramble=True, seed=np.random.default_rng(seed)).random_base2(power)
        points.append(np.column_stack((np.full(len(pose), (facet+.5)/facet_count), pose)))
    return np.concatenate(points)


def prepare_context(root, integration_path, model_path=None, production=False, output=None, *, pilot_power=None, stratified_surfaces=None):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_chem import read_oracle_sonic_contract,read_molecular_symmetry
    from matrix_oracle import reaction_contacts_from_request
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    from matrix_kinetics.vrc_coordinates import compile_oracle_smith_surfaces
    from matrix_kinetics.vrc_tst import RigidFragment
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction, SignedLocalRadialCorrection
    from matrix_kinetics.capture_contact_window import ContactWindowInteraction
    info=json.loads((root/'request.json').read_text());q=json.loads(integration_path.read_text())
    for key in ('coordinate_file','reaction_contacts'):
        if sha256_file(q[key])!=q['input_sha256'][key]:raise ValueError('frozen integration input changed')
    source=np.load(root/'observations.npz');xyz=source['xyz'][0]
    contract=read_oracle_sonic_contract(q['coordinate_file'])
    contacts=reaction_contacts_from_request(contract,json.loads(Path(q['reaction_contacts']).read_text()))
    b=compile_oracle_smith_surfaces(contract,read_gic_definition_from_xyzin(q['coordinate_file']),
        q['masses_amu'],q['radii_angstrom'],reaction_contacts=contacts,
        symmetry_operations=read_molecular_symmetry(q['coordinate_file']).operations,coordinate_source=q['coordinate_file'])
    # Native frozen-contact mapping, with the exact source QM monomer geometries.
    fragments=tuple(RigidFragment(mass_eckart_align(xyz[np.asarray(atoms)-1],f.coordinates_angstrom,f.masses_amu),f.masses_amu)
        for atoms,f in zip(b.fragment_atoms,b.fragments))
    lookup={atom:(owner,index) for owner,atoms in enumerate(b.fragment_atoms) for index,atom in enumerate(atoms)}
    endpoints={}
    for contact in b.provenance['attachment_records']:
        if any(e['kind']!='ATOM' for e in contact['endpoints']):raise ValueError('declared structural-site mapping required')
        indices=sorted(lookup[int(e['identifier'])] for e in contact['endpoints'])
        endpoints[contact['facet_index']]=tuple(fragments[owner].coordinates_angstrom[index] for owner,index in indices)
    surfaces=tuple(tuple(replace(f,pivot_a_angstrom=endpoints[i][0],pivot_b_angstrom=endpoints[i][1]) for i,f in enumerate(row)) for row in b.surfaces)
    b=replace(b,fragments=fragments,surfaces=surfaces)
    reference=ScanCompletedPairInteraction.from_dict(json.loads(Path(info['reference']).read_text()))
    model_path=model_path or root/'regular_b2/model.json'
    record = json.loads(model_path.read_text())
    owners = {'matrix.bane.contact_window.v1': ContactWindowInteraction,
              'matrix.bane.local_analytic_radial.v1': LocalAnalyticRadialInteraction,
              'matrix.bane.signed_local_radial_correction.v1': SignedLocalRadialCorrection}
    candidate = owners[record['schema']].from_dict(record)
    temperatures=q['temperatures_kelvin'];settings=q['quadrature'];power=settings['pilot_min_power'];replicates=settings['replicates'];seed=settings['seed']
    if production:
        power=settings['power'];seed+=104729
    if pilot_power is not None:
        if production or pilot_power < settings['pilot_min_power']:
            raise ValueError('Pilot power override requires pilot mode and cannot shrink the frozen pilot')
        power = pilot_power
    out=output or root/('flux_production' if production else 'flux_pilot');out.mkdir(exist_ok=True)
    identity=dict(host=host,source_sha256=info['source_sha256'],reference_sha256=sha256_file(info['reference']),
        model_sha256=sha256_file(model_path),integration_request_sha256=sha256_file(integration_path),
        driver_sha256=sha256_file(__file__),power=power,replicates=replicates,seed=seed,
        temperatures_kelvin=temperatures,radii_angstrom=q['radii_angstrom'],
        scope='paired native canonical comparison; reference-model sensitivity only; no absolute QM flux accuracy claim')
    if stratified_surfaces:
        identity['stratified_surfaces'] = {str(k): int(v) for k, v in stratified_surfaces.items()}
    if (out/'identity.json').exists():
        saved=json.loads((out/'identity.json').read_text())
        ignored = {'driver_sha256', 'scope'}
        if ({k: v for k, v in saved.items() if k not in ignored} !=
                {k: v for k, v in identity.items() if k not in ignored}):
            raise ValueError('pilot numerical identity changed')
        identity=saved
    else:atomic_json_write(out/'identity.json',identity,allow_nan=False)
    engines=[b.engine(f,potential_id=sha256_file(p),rotationally_invariant=True,batch_size=q['engine']['batch_size'])
        for f,p in ((reference,info['reference']),(candidate,model_path))]
    return dict(binding=b,engines=engines,source=source,info=info,request=q,reference=reference,candidate=candidate,identity=identity,out=out)


def run(root,integration_path,model_path=None,production=False,output=None, *,
        pilot_power=None, pilot_prefix=None, stratified_surfaces=None):
    from matrix_core import atomic_json_write
    from matrix_kinetics.vrc_adaptive import canonical_flux_function
    ctx=prepare_context(root,integration_path,model_path,production,output,pilot_power=pilot_power,
                        stratified_surfaces=stratified_surfaces)
    b,engines,q,identity,out=(ctx[k] for k in ("binding","engines","request","identity","out"))
    surfaces=b.surfaces;temperatures=q["temperatures_kelvin"];settings=q["quadrature"]
    power=identity["power"];replicates=identity["replicates"];seed=identity["seed"]
    prefix_count = 0
    if pilot_prefix is not None:
        if production:
            raise ValueError('Pilot prefixes cannot be reused for independent production')
        prefix_identity = json.loads((pilot_prefix/'identity.json').read_text())
        excluded = {'driver_sha256', 'scope', 'power', 'stratified_surfaces'}
        if any(prefix_identity.get(k) != v for k, v in identity.items() if k not in excluded):
            raise ValueError('Stored pilot prefix has a different numerical identity')
        if prefix_identity.get('stratified_surfaces'):
            raise ValueError('Prefix reuse requires an unstratified saved prefix')
        if prefix_identity['power'] > power or (prefix_identity['power'] == power and not stratified_surfaces):
            raise ValueError('Pilot prefix must be smaller than the new pilot')
        prefix_count = 1 << prefix_identity['power']
    rows=[]
    for i,facets in enumerate(surfaces):
        path=out/f'surface_{i:02d}.json'
        if path.exists():rows.append(json.loads(path.read_text()));continue
        start=time.monotonic();values=[]
        functions=[canonical_flux_function(e,facets,temperatures) for e in engines]
        count = 0 if str(i) in identity.get('stratified_surfaces', {}) else prefix_count
        if count:
            with np.load(pilot_prefix/f'surface_{i:02d}.npz') as saved:
                prefix = saved['flux_contributions']
            if prefix.shape != (replicates, len(engines), count, len(temperatures)):
                raise ValueError('Stored pilot prefix shape does not match the request')
        for rep in range(replicates):
            points = surface_points(identity, i, rep, len(facets))
            if count == len(points):
                values.append(prefix[rep])
            else:
                suffix = np.array([f(points[count:]) for f in functions])
                values.append(np.concatenate((prefix[rep], suffix), axis=1) if count else suffix)
        v=np.asarray(values);means=v.mean(2);delta=means[:,1]-means[:,0]
        mean=means.mean(0);se=means.std(0,ddof=1)/np.sqrt(replicates);dse=delta.std(0,ddof=1)/np.sqrt(replicates)
        row=dict(surface_index=i,radius_angstrom=q['radii_angstrom'][i],reference_flux=mean[0].tolist(),candidate_flux=mean[1].tolist(),
            reference_standard_error=se[0].tolist(),candidate_standard_error=se[1].tolist(),paired_delta_standard_error=dse.tolist(),
            paired_relative_difference=(delta.mean(0)/mean[0]).tolist(),seconds=time.monotonic()-start)
        np.savez_compressed(out/f'surface_{i:02d}.npz',flux_contributions=v)
        atomic_json_write(path,row,allow_nan=False);rows.append(row);print(json.dumps(row),flush=True)
    ref=np.array([r['reference_flux'] for r in rows]);fit=np.array([r['candidate_flux'] for r in rows])
    report=dict(identity=identity,reference_bottleneck_indices=ref.argmin(0).tolist(),candidate_bottleneck_indices=fit.argmin(0).tolist(),
        reference_variational_flux=ref.min(0).tolist(),candidate_variational_flux=fit.min(0).tolist(),
        relative_variational_difference=(fit.min(0)/ref.min(0)-1).tolist(),accuracy_claimed=False,production_completed=production,
        pilot_reused_points_per_replicate=prefix_count,rows=rows)
    atomic_json_write(out/'summary.json',report,allow_nan=False);print(json.dumps({k:v for k,v in report.items() if k not in ('identity','rows')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--integration',type=Path,required=True)
    p.add_argument('--model',type=Path);p.add_argument('--production',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();run(a.root,a.integration,a.model,a.production,a.output)
