"""Fit a retained finite acquisition with native radial shape constraints.

No electronic jobs or new configurations are generated. The high-level
reference modifies electronic targets, never the final potential function.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def run(root,output):
    from qualify_rigid_water import verify_host,save
    from matrix_architect.capture_native_fit import fit_single_well_interfragment
    from matrix_architect.capture_refit import radial_reference_operators
    from matrix_zaff.fragment_dipole import FragmentDipoleInteraction
    from matrix_smith.fragment_response import rigid_fragment_tangent_frames
    from matrix_oracle.auxiliary_contacts import qualified_vdw_radius
    verify_host()
    folder=root/'electronic_completion'
    data=np.load(folder/'qualified_reduction/interaction_targets.npz')
    request=json.loads((folder/'request.json').read_text())
    calibration=json.loads((folder/'qualified_reduction/calibration.json').read_text())
    # Reuse retained pair identities/equivalences, not fitted coefficients.
    catalog=json.loads((root/'signed_inverse_power_fit/fit.json').read_text())
    dipole=FragmentDipoleInteraction.from_dict(json.loads((folder/'zaff_fit/dipole.json').read_text()))
    fragments=[np.array(j['atom_indices_zero_based'],int) for j in request.get('fragment_records',[])]
    if not fragments:
        from matrix_chem import read_oracle_sonic_contract
        public=json.loads((root/'public_command/request.json').read_text())
        contract=read_oracle_sonic_contract(public['coordinate_file'])
        from matrix_kinetics import compile_oracle_smith_surfaces
        from matrix_smith import read_gic_definition_from_xyzin
        binding=compile_oracle_smith_surfaces(contract,read_gic_definition_from_xyzin(public['coordinate_file']),public['masses_amu'],[3.,6.])
        fragments=[np.array(g)-1 for g in binding.fragment_atoms]
    xyz=data['xyz_angstrom'];frames=rigid_fragment_tangent_frames(xyz,fragments)
    a,b=request['reference_contact_atoms_zero_based'];delta=xyz[:,a]-xyz[:,b]
    radii=np.linalg.norm(delta,axis=1)
    value,first=radial_reference_operators(request['radial_nodes_angstrom'],radii)
    difference=data['radial_reference_hartree']-data['energy_hartree'][:len(request['radial_nodes_angstrom'])]
    correction_gradient=np.zeros_like(xyz)
    correction_gradient[:,a]=.529177210903*(first@difference)[:,None]*delta/radii[:,None]
    correction_gradient[:,b]=-correction_gradient[:,a]
    energy=data['energy_hartree']+value@difference
    gradient=data['gradient_hartree_per_bohr']+correction_gradient.reshape(len(xyz),-1)
    energy-=dipole(xyz)
    gradient-=np.array([dipole.cartesian_jet(x)[1]for x in xyz])
    from matrix_chem.topology.elements import atomic_number
    numbers=[atomic_number(s)for s in request['jobs'][0]['atoms']]
    minimum=np.zeros(max(catalog['pair_groups'])+1)
    for (a,b),group in zip(catalog['pairs'],catalog['pair_groups']):
        minimum[group]=qualified_vdw_radius(numbers[a])[0]+qualified_vdw_radius(numbers[b])[0]
    weights=1/(1+np.maximum(data['energy_hartree'],0)/(1000/219474.6313705))**2
    model,report=fit_single_well_interfragment(xyz,energy,gradient,pairs=catalog['pairs'],
        pair_groups=catalog['pair_groups'],minimum_distances_angstrom=minimum,
        validation_indices=data['validation_indices'],gradient_directions=frames,
        observation_weights=weights,provenance=calibration['source_sha256'])
    record=dict(schema='matrix.zaff.vrc-electronic-fit.v2',pair=model.to_dict(),
                dipole=dipole.to_dict(),report=report)
    save(output,record)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();print(json.dumps(run(args.root,args.output),indent=2))
