"""Combine an archived harmonic Cartesian field with native anharmonic tensors.

Atom correspondence is acquisition data; it is validated by atomic numbers,
geometry and mode overlaps. No experimental frequency enters construction.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_gaussian.parsers import read_gaussian_log_cartesian_hessian,read_gaussian_log_geometry
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.dual_level import with_cartesian_harmonic_field,planar_mode_projector
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_gf.harmonic import CM_PER_HARTREE


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('field','harmonic-log','atom-map','assignments','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--harmonic-label',required=True)
    parser.add_argument('--harmonic-sector',choices=('all','in-plane'),default='all')
    parser.add_argument('--symmetry-distance-tolerance-angstrom',type=float,default=1e-5)
    parser.add_argument('--symmetry-action-tolerance',type=float,default=1e-7)
    parser.add_argument('--maximum-hessian-symmetry-relative-error',type=float,default=1e-6)
    parser.add_argument('--maximum-geometry-rms-angstrom',type=float,default=.05)
    parser.add_argument('--minimum-mode-overlap',type=float,default=.9)
    args=parser.parse_args()
    arrays=dict(np.load(args.field))
    mapping=json.loads(args.atom_map.read_text())
    atom_map=np.asarray(mapping['atom_map_one_based'],int)-1
    n=len(arrays['atomic_numbers'])
    if sorted(atom_map.tolist())!=list(range(n)):
        raise ValueError('bijective atom correspondence required')
    geometry=read_gaussian_log_geometry(args.harmonic_log)
    from matrix_chem.topology.elements import atomic_number
    numbers=np.array([atomic_number(symbol) for symbol in geometry.atoms])
    if not np.array_equal(numbers[atom_map],arrays['atomic_numbers']):
        raise ValueError('atom mapping changes chemical elements')
    high=np.asarray(geometry.coordinates_angstrom)[atom_map]
    low=arrays['geometry_bohr']*.529177210903
    masses=arrays['masses_amu']
    hc=np.average(high,axis=0,weights=masses)
    lc=np.average(low,axis=0,weights=masses)
    u,_,vt=np.linalg.svd((high-hc).T@(masses[:,None]*(low-lc)))
    rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    aligned=(high-hc)@rotation+lc
    rms=float(np.sqrt(np.average(np.sum((aligned-low)**2,axis=1),weights=masses)))
    if rms>args.maximum_geometry_rms_angstrom:
        raise ValueError('geometry mismatch exceeds declared shared-tangent tolerance')
    hessian=read_gaussian_log_cartesian_hessian(args.harmonic_log).reshape(n,3,n,3)
    hessian=hessian[atom_map][:,:,atom_map,:]
    aligned_hessian=np.einsum('ai,manb,bj->minj',rotation,hessian,rotation).reshape(3*n,3*n)
    jacobian=arrays.get('coordinate_cartesian_jacobian',arrays['mass_normal_modes'])
    assignments=json.loads(args.assignments.read_text())
    field=SonicVPT2Input(*(arrays[k] for k in ('f2','f3','f4','g0','g1','g2')),0.,
                         quartic_coverage=assignments['quartic_coverage'])
    from matrix_chem import MolecularGeometry
    from matrix_chem.topology.elements import atomic_symbol
    from matrix_chem.symmetry import analyze_molecular_symmetry,cartesian_operation_matrix
    reference_geometry=MolecularGeometry(atoms=tuple(atomic_symbol(int(z)) for z in arrays['atomic_numbers']),
                                        coordinates_angstrom=low)
    symmetry=analyze_molecular_symmetry(reference_geometry,
        distance_tolerance=args.symmetry_distance_tolerance_angstrom,inertia_tolerance=1e-5,
        max_rotation_order=12)
    weights=np.repeat(masses,3)
    gram=jacobian.T@(weights[:,None]*jacobian)
    if np.max(abs(field.metric_sonic@gram-np.eye(len(gram))))>args.symmetry_action_tolerance:
        raise ValueError('coordinate Jacobian mass metric differs from the native field')
    raw_actions=[]
    common_operations=[]
    hessian_symmetry_errors=[]
    for operation in symmetry.operations:
        cartesian=cartesian_operation_matrix(operation.rotation,np.asarray(operation.permutation)-1)
        permutation=np.asarray(operation.permutation)-1
        if not np.allclose(masses,masses[permutation],atol=1e-12,rtol=0):
            continue
        centered=aligned-np.average(aligned,axis=0,weights=masses)
        geometry_error=np.max(np.linalg.norm((cartesian@centered.ravel()).reshape(n,3)-centered,axis=1))
        if geometry_error>args.symmetry_distance_tolerance_angstrom:
            continue
        hessian_error=float(np.linalg.norm(cartesian.T@aligned_hessian@cartesian-aligned_hessian)
            /max(np.linalg.norm(aligned_hessian),np.finfo(float).tiny))
        if hessian_error>args.maximum_hessian_symmetry_relative_error:
            raise ValueError('harmonic Hessian breaks a shared molecular symmetry beyond acquisition tolerance')
        common_operations.append(operation.label)
        hessian_symmetry_errors.append(hessian_error)
        raw_actions.append(np.linalg.solve(gram,jacobian.T@(weights[:,None]*(cartesian@jacobian))))
    selector=None
    selection=None
    if args.harmonic_sector=='in-plane':
        selector,selection=planar_mode_projector(low,masses,jacobian,field.metric_sonic,
            planarity_tolerance_angstrom=args.symmetry_distance_tolerance_angstrom,
            representation_tolerance=args.symmetry_action_tolerance)
    composite=with_cartesian_harmonic_field(field,aligned_hessian,jacobian,
        symmetry_actions=raw_actions,symmetry_tolerance=args.symmetry_action_tolerance,
        harmonic_projector=selector)
    frequencies,modes,*_=_modalize_sonic_field(composite)
    _,old_modes,*_=_modalize_sonic_field(field)
    if selector is not None:
        eigenvalues,metric_vectors=np.linalg.eigh(field.metric_sonic)
        inverse_root=(metric_vectors/np.sqrt(eigenvalues))@metric_vectors.T
        old_whitened=inverse_root@old_modes
        fractions=np.diag(old_whitened.T@selector@old_whitened)
        selection.update(reference_mode_in_plane_fractions=fractions.tolist(),
            high_level_reference_modes_one_based=(np.flatnonzero(fractions>.5)+1).tolist(),
            retained_low_level_reference_modes_one_based=(np.flatnonzero(fractions<.5)+1).tolist())
        arrays['harmonic_sector_projector']=selector
    old_cartesian=jacobian@old_modes
    new_cartesian=jacobian@modes
    weights=np.repeat(masses,3)
    overlap=old_cartesian.T@(weights[:,None]*new_cartesian)
    overlap/=np.linalg.norm(old_cartesian*np.sqrt(weights[:,None]),axis=0)[:,None]
    overlap/=np.linalg.norm(new_cartesian*np.sqrt(weights[:,None]),axis=0)[None,:]
    rows,columns=linear_sum_assignment(-abs(overlap)**2)
    assignment=np.empty(len(rows),int);assignment[rows]=columns
    matched=abs(overlap[rows,columns])
    if min(matched)<args.minimum_mode_overlap:
        raise ValueError('mode correspondence below declared overlap tolerance')
    arrays['symmetry_actions']=np.asarray(composite.symmetry_actions)
    arrays['symmetry_tolerance']=np.asarray(composite.symmetry_tolerance)
    arrays['f2']=composite.harmonic_sonic
    arrays['coordinate_cartesian_jacobian']=jacobian
    arrays['mass_normal_modes']=new_cartesian
    gamma=np.sqrt(frequencies*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    arrays['displacement_per_q_bohr']=new_cartesian/gamma
    arrays['frequencies_cm']=frequencies
    args.output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.output/'dual_level_field.npz',**arrays)
    assignments['method']=args.harmonic_label+' '+args.harmonic_sector+' harmonic + '+assignments['method']+' retained harmonic/anharmonic'
    old_assignment=dict(assignments['modes_one_based'])
    assignments['modes_one_based']={label:int(assignment[index-1]+1) for label,index in old_assignment.items()}
    (args.output/'assignments.json').write_text(json.dumps(assignments,indent=2)+'\n')
    report=dict(schema='matrix.trinity.dual-level-field.v1',
        harmonic_method=args.harmonic_label,harmonic_sector=args.harmonic_sector,sector_selection=selection,harmonic_source=str(args.harmonic_log),anharmonic_source=str(args.field),
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                       (args.field,args.harmonic_log,args.atom_map,args.assignments)},
        geometry_rms_angstrom=rms,rotation_high_to_low=rotation.tolist(),
        molecular_point_group=symmetry.point_group,symmetry_operation_count=len(raw_actions),
        common_symmetry_operations=common_operations,
        maximum_hessian_symmetry_relative_error=max(hessian_symmetry_errors),
        symmetry_action_tolerance=args.symmetry_action_tolerance,
        maximum_action_repair=float(np.max(abs(np.asarray(raw_actions)-np.asarray(composite.symmetry_actions)))),
        symmetry_projection='finite-group Reynolds projector; structural zeros from its diagonal',
        atom_map_low_to_high_one_based=(atom_map+1).tolist(),
        mode_map_low_to_high_one_based=(assignment+1).tolist(),matched_overlaps=matched.tolist(),
        low_frequencies_cm=np.asarray(np.load(args.field)['frequencies_cm']).tolist(),
        high_frequencies_cm=frequencies.tolist(),
        off_diagonal_quadratic_norm=float(np.linalg.norm(composite.harmonic_sonic-np.diag(np.diag(composite.harmonic_sonic)))),
        unchanged_low_level_tensors=['f3','f4','g0','g1','g2','d1','d2','d3'],
        coordinate_frame='low-level chart; high-level stationary quadratic potential identified in the common tangent',
        quartic_model='supplied '+field.quartic_coverage+' polynomial, rotated together with all tensors by native modalization')
    (args.output/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(geometry_rms_angstrom=rms,minimum_overlap=float(min(matched)),
                          harmonic_frequencies_cm=frequencies.tolist()),indent=2))


if __name__=='__main__':
    main()
