"""Finite electronic-fit control and explicitly labelled capture diagnostics.

Consumes acquired/reduced data only. No QM calls, data enlargement, fitted
rates or promotion of a failed electronic potential are performed.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np


def run(root,output,*,diagnostic_flux=False):
    from qualify_rigid_water import verify_host,save
    from matrix_architect.capture_refit import interpolate_capture_radial_residual
    from matrix_kinetics.vrc_workflow import load_electronic_capture_interaction,check_rigid_motion_invariance
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from scipy.constants import physical_constants,Boltzmann
    host=verify_host();folder=root/'electronic_completion';output.mkdir(parents=True,exist_ok=True)
    selected=json.loads((folder/'zaff_fit/native_shape_fit.json').read_text())
    if selected.get('schema')!='matrix.zaff.vrc-electronic-fit.v2':
        raise ValueError('native shape-preserving electronic fit required')
    data=np.load(folder/'qualified_reduction/interaction_targets.npz')
    request=json.loads((folder/'request.json').read_text());public=json.loads((root/'public_command/request.json').read_text())
    xyz=data['xyz_angstrom'];held=data['validation_indices'];radii=np.asarray(request['radial_nodes_angstrom'])
    calibration=json.loads((folder/'qualified_reduction/calibration.json').read_text())
    record=dict(selected,
        capture_scope='rigid fragments; no fitted reaction-rate targets',
        electronic_target='MC-PDFT with bounded full-energy hybrid and CCSD(T) radial reference',
        high_level_reference_policy='reference energies constrain the fitted field; no additive potential replacement')
    save(output/'potential.json',record)
    # Reading for excluded-data inspection is diagnostic. Flux evaluation is
    # separately gated below by qualification or an explicit diagnostic flag.
    field=load_electronic_capture_interaction(output/'potential.json',diagnostic=True)
    radial_error=float(max(abs(field(xyz[:len(radii)])-data['radial_reference_hartree'])))
    record['report']['reference_calibration_qualified']=radial_error<=1e-4
    record['report']['qualified']=bool(record['report']['qualified']and record['report']['reference_calibration_qualified'])
    save(output/'potential.json',record)
    correction=interpolate_capture_radial_residual(radii,data['radial_reference_hartree']-data['energy_hartree'][:len(radii)],provenance=calibration['source_sha256'])
    a,b=request['reference_contact_atoms_zero_based'];rr=np.linalg.norm(xyz[:,a]-xyz[:,b],axis=1)
    target=data['energy_hartree']+correction.batch_jets(rr,np.ones((len(rr),1)))[:,0]/219474.6313705
    difference=field(xyz)-target
    temperatures=np.array([200.,300.,500.]);hartree_J=physical_constants['Hartree energy'][0]
    summary=dict(host=host,qualified=bool(record['report']['qualified']),
        diagnostic_only=not record['report']['qualified'],new_electronic_geometries=0,
        excluded_energy_errors_cm=(difference[held]*219474.6313705).tolist(),
        reference_radial_closure_max_hartree=radial_error,
        temperatures_K=temperatures.tolist(),
        largest_excluded_local_weight_relative_error=[float(np.max(abs(np.expm1(-difference[held]*hartree_J/(Boltzmann*t)))))for t in temperatures],
        local_weight_error_scope='four excluded configurations only; not a global flux error bound',
        rigid_motion_invariance=check_rigid_motion_invariance(field,xyz),model_selection=record['report'])
    save(output/'summary.json',summary)
    np.savez(output/'excluded_comparison.npz',target_hartree=target,predicted_hartree=field(xyz),validation_indices=held)
    if record['report']['qualified'] or diagnostic_flux:
        distances=[2.5,3.,3.5,4.,4.5,5.,6.,8.,12.,24.]
        binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(public['coordinate_file']),
            read_gic_definition_from_xyzin(public['coordinate_file']),public['masses_amu'],distances)
        engine=binding.engine(field,potential_id=field.potential_id,rotationally_invariant=True,batch_size=2048)
        # Inspect the actual exposed geometric domain without any new source
        # energies. This is a shape diagnostic, not quantum validation.
        from scipy.stats import qmc
        probe=qmc.Sobol(5,scramble=True,seed=917321).random_base2(8)
        shapes=[]
        for distance,surface in zip(distances,binding.surfaces):
            values=[]
            for index in range(len(surface)):
                center,rotation,_,exposed=engine.surface_geometry(surface,index,probe)
                geom=np.concatenate((np.broadcast_to(engine.a.coordinates_angstrom,(len(center),*engine.a.coordinates_angstrom.shape)),
                    np.einsum('nij,aj->nai',rotation,engine.b.coordinates_angstrom)+center[:,None,:]),axis=1)
                if np.any(exposed):values.extend(engine.energy(geom[exposed]).tolist())
            shapes.append(dict(distance_angstrom=distance,minimum_cm=float(min(values)*219474.6313705),maximum_cm=float(max(values)*219474.6313705)))
        summary['analytic_shape_probe']=shapes
        save(output/'summary.json',summary)
        try:
            result=engine.variational_search(binding.surfaces,temperatures,seed=729163,
                min_power=8,max_power=10,replicates=4,relative_tolerance=.02,
                production_settings=dict(min_power=10,max_power=13,relative_tolerance=.01))
        except FloatingPointError as error:
            summary.update(flux_quadrature_converged=False,diagnostic_flux_failure=str(error),
                rate_reported=False,potential_clipping_applied=False)
            save(output/'summary.json',summary)
            print(json.dumps({k:v for k,v in summary.items()if k!='model_selection'},indent=2));return
        flux=dict(result);flux['pilot']=[asdict(v)for v in result['pilot']]
        flux['production']={str(k):asdict(v)for k,v in result['production'].items()}
        flux.update(diagnostic_only=summary['diagnostic_only'],electronic_fit_qualified=summary['qualified'],
            candidate_distances_angstrom=distances,temperatures_K=temperatures.tolist(),coordinate_provenance=binding.provenance)
        save(output/'flux.json',flux)
        summary['flux_quadrature_converged']=result['converged']
        summary['diagnostic_flux_cm3_molecule_s']=result['rates_cm3_molecule_s']
        summary['selected_distances_angstrom']=[distances[i]for i in result['selected_indices']]
        save(output/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items()if k!='model_selection'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--diagnostic-flux',action='store_true',help='explicitly allow flux sensitivity with an unqualified field')
    args=parser.parse_args();run(args.root,args.output,diagnostic_flux=args.diagnostic_flux)
