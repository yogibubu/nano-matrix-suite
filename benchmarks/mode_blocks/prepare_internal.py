"""Geometric ESALC-I rechart of an archived molecular polynomial. No QM calls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.parsers import read_gaussian_log_geometry
from matrix_smith import (write_sonic_build_sections_from_cartesian, build_vibronic_esalc_chart,
                          build_gic_b_matrix, gic_definition_section_lines)
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative
from matrix_trinity.curvilinear_rechart import rechart_rectilinear_field, rechart_property_derivatives
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field, solve_sonic_gvpt2
from matrix_trinity.targeted_polyads import _encode, _decode
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--mass-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jet-step', type=float, default=.02)
    parser.add_argument('--coordinate-basis', choices=('esalc','valence-svd'), default='esalc', help='Frozen valence basis; SVD selects a well-conditioned span from the full bond/angle/torsion pool')
    parser.add_argument('--geometry-xyz', type=Path, help='Explicit geometry in the archived harmonic-direction frame')
    parser.add_argument('--preserve-geometry', action='store_true', help='Build internal coordinates at the supplied geometry without idealizing it')
    parser.add_argument('--fields-only', action='store_true', help='Save coherent internal potential, metric and dipole without requiring an existing spectroscopy reference')
    parser.add_argument('--jets-only', action='store_true', help='Save resumable geometric derivatives before field/spectroscopy transport')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    high = args.case.parents[1]/'sources/benzonitrile_revDSD_harmonic.out'
    if args.geometry_xyz is None:
        geometry = read_gaussian_log_geometry(high)
    else:
        from types import SimpleNamespace
        rows=[row.split() for row in args.geometry_xyz.read_text().splitlines()[2:] if row.strip()]
        if len(rows)!=int(args.geometry_xyz.read_text().splitlines()[0]):
            raise ValueError('XYZ atom count differs from its coordinate rows')
        geometry=SimpleNamespace(atoms=tuple(row[0] for row in rows),
            coordinates_angstrom=np.array([[float(x) for x in row[1:4]] for row in rows]))
    xyz = np.asarray(geometry.coordinates_angstrom)
    masses = read_gaussian_fchk(args.mass_reference).masses_amu
    directions = np.load(args.case/'harmonic_reference.npz')['cartesian_directions']*.529177210903
    path = args.output/'geometry.xyz'
    path.write_text(f'{len(xyz)}\nArchived harmonic geometry; no electronic calculation\n'+
        '\n'.join(f'{atom} {x:.14f} {y:.14f} {z:.14f}' for atom, (x,y,z) in zip(geometry.atoms, xyz))+'\n')
    chart = args.output/'internal.xyzin'
    definition_signature=hashlib.sha256(path.read_bytes()+str(not args.preserve_geometry).encode()).hexdigest()
    definition_record=args.output/'coordinate_definition.sha256'
    explicit_geometry_changed=((args.geometry_xyz is not None or args.preserve_geometry) and
        (not definition_record.exists() or definition_record.read_text().strip()!=definition_signature))
    if explicit_geometry_changed or not chart.exists() or '#ORACLE_SONIC_CONTRACT' not in chart.read_text():
        write_sonic_build_sections_from_cartesian(path, chart, symmetrize=not args.preserve_geometry)
        definition_record.write_text(definition_signature+'\n')
    if args.coordinate_basis=='valence-svd':
        from matrix_smith.vibronic_chart import build_vibronic_valence_chart
        definition=build_vibronic_valence_chart(chart)
    else:
        definition = build_vibronic_esalc_chart(chart)
    reference = np.asarray(definition.reference_coordinates_angstrom)
    x = xyz-np.average(xyz,axis=0,weights=masses)
    y = reference-np.average(reference,axis=0,weights=masses)
    u, _, vt = np.linalg.svd(x.T@(masses[:,None]*y))
    rotation = u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    error = float(np.max(abs(x@rotation-y)))
    if args.preserve_geometry:
        from dataclasses import replace
        # Keep the frozen valence-coordinate basis, but evaluate every
        # derivative at the actual field geometry in that basis' rigid frame.
        reference=x@rotation+np.average(reference,axis=0,weights=masses)
        definition=replace(definition,reference_coordinates_angstrom=reference,symmetrize=False)
    elif error > 1e-7:
        raise ValueError(f'chart geometry differs from the archived harmonic geometry: {error}')
    J = np.einsum('aci,cd->adi', directions.reshape(len(xyz),3,-1),rotation).reshape(3*len(xyz),-1)
    B = np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=reference).rows)
    tangent = B@J
    inverse = np.linalg.inv(tangent)
    print('internal chart ready',tangent.shape,'condition',np.linalg.cond(tangent),flush=True)
    def prime(geometry):
        result = build_sparse_gic_b_matrix_derivative(definition,coordinates_angstrom=geometry)
        if result.numerical_fallback_primitives:
            raise ValueError('analytic internal B derivatives required')
        return np.einsum('op,pab,aj,bk->ojk',inverse,result.to_dense(),J,J,optimize=True)
    signature = hashlib.sha256(chart.read_bytes()+args.case.joinpath('harmonic_reference.npz').read_bytes()+str(args.jet_step).encode()+(args.coordinate_basis.encode() if args.coordinate_basis!='esalc' else b'')).hexdigest()
    jet_path = args.output/'coordinate_jets.npz'
    if jet_path.exists() and str(np.load(jet_path)['signature'])==signature:
        with np.load(jet_path) as z:
            second, third, fine_error = z['second'],z['third'],float(z['fine_error'])
    else:
        second = prime(reference)
        third = np.empty((len(tangent),)*4)
        errors=[]
        for k in range(len(tangent)):
            delta = args.jet_step*J[:,k].reshape(reference.shape)
            coarse=(prime(reference+delta)-prime(reference-delta))/(2*args.jet_step)
            fine=(prime(reference+delta/2)-prime(reference-delta/2))/args.jet_step
            third[:,:,:,k]=(4*fine-coarse)/3
            errors.append(float(np.max(abs(fine-coarse))/3))
            if k%5==0:print('geometric jets',k+1,'/',len(tangent),flush=True)
        fine_error=max(errors)
        np.savez_compressed(jet_path,second=second,third=third,fine_error=fine_error,signature=signature)
    if args.jets_only:
        print('geometric derivatives saved',str(jet_path),'Richardson error',fine_error,flush=True)
        return
    source=np.load(args.case/'field.npz');dipole=np.load(args.case/'dipole.npz')
    w=source['frequencies_cm'];n=len(w)
    gamma=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    def scale(array, inverse=False):
        result=array.copy()
        for axis in range(array.ndim):
            shape=[1]*array.ndim;shape[axis]=n
            result=result/gamma.reshape(shape) if inverse else result*gamma.reshape(shape)
        return result
    native=SonicVPT2Input(np.diag((w/HESSIAN_EIGENVALUE_TO_CM)**2),
        scale(source['cubic_cm'])/CM_PER_HARTREE,scale(source['semidiagonal_quartic_cm'])/CM_PER_HARTREE,
        np.eye(n),np.zeros((n,)*3),np.zeros((n,)*4),0.,quartic_coverage='semidiagonal')
    internal,details=rechart_rectilinear_field(native,second,third)
    properties=[]
    for key in ('D1','D2','D3_repeated_model'):
        array=dipole[key]
        properties.append(np.stack([scale(component) for component in array]))
    linear_properties=rechart_property_derivatives(properties[0],np.zeros_like(properties[1]),np.zeros_like(properties[2]),
        details['inverse_second'],details['inverse_third'])
    properties=rechart_property_derivatives(*properties,details['inverse_second'],details['inverse_third'])
    properties=[np.einsum('ab,b...->a...',rotation.T,t) for t in properties]
    linear_properties=[np.einsum('ab,b...->a...',rotation.T,t) for t in linear_properties]
    modal=_modalize_sonic_field(internal)
    displacement=modal[1]/gamma[None,:]
    from opt_einsum import contract
    modal_properties=[]
    for rank,(array,linear_array) in enumerate(zip(properties,linear_properties),1):
        labels='ijk'[:rank];inputs='abc'[:rank]
        expression='z'+inputs+','+','.join(a+b for a,b in zip(inputs,labels))+'->z'+labels
        modal_properties.append(contract(expression,np.concatenate((array,linear_array)),*([displacement]*rank)))
    np.testing.assert_allclose(modal[0],w,atol=1e-8)
    np.savez_compressed(args.output/'internal_field.npz',**{name:np.asarray(getattr(internal,name)) for name in
        ('harmonic_sonic','cubic_sonic','quartic_sonic','metric_sonic','metric_first_sonic','metric_second_sonic','pseudopotential_cm')},
        frequencies_cm=modal[0],cubic_cm=modal[2],quartic_cm=modal[3],metric_first_cm=modal[4],metric_second_cm=modal[5])
    np.savez_compressed(args.output/'internal_dipole.npz',D1=modal_properties[0][:3],D2=modal_properties[1][:3],D3=modal_properties[2][:3],
        D1_M=modal_properties[0][3:],D2_M=modal_properties[1][3:],D3_M=modal_properties[2][3:])
    (args.output/'gic_definition.txt').write_text('\n'.join(gic_definition_section_lines(definition))+'\n')
    if args.fields_only:
        report=dict(modes=n,coordinate_basis=args.coordinate_basis,tangent_condition=float(np.linalg.cond(tangent)),coordinate_jet_signature=signature,coordinate_jet_step=args.jet_step,
            jet_Richardson_maximum_error=fine_error,geometry_preserved=bool(args.preserve_geometry),
            harmonic_frequency_maximum_difference_cm=float(np.max(abs(modal[0]-w))),
            metric_first_norm_cm=float(np.linalg.norm(modal[4])),metric_second_norm_cm=float(np.linalg.norm(modal[5])),
            source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (args.case/'field.npz',args.case/'dipole.npz',args.case/'harmonic_reference.npz')},
            property_rule='Potential, metric, M+E and the linear-surface M derivatives transported together; all mixed indices retained.',
            elapsed_s=perf_counter()-started)
        (args.output/'internal_field_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
        return
    raw=json.loads((args.case/'ch_comparison/polyads.json').read_text(),object_hook=_decode)['result']
    print('solving full internal reference on archived support',flush=True)
    result=solve_sonic_gvpt2(internal,candidate_states=tuple(map(tuple,raw['states'])),max_quanta=3,
        max_mode_quanta=3,max_states=1024,resonance_policy='gdv',_workspace={'modalized':modal})
    from dataclasses import asdict
    (args.output/'polyads.json').write_text(json.dumps(dict(result=asdict(result)),default=_encode)+'\n')
    report=dict(new_electronic_jobs=0,coordinate_model='SMITH valence ESALC-I, common mass-normal tangent, analytic B prime and Richardson B second',
        geometry_alignment_max_angstrom=error,condition=float(np.linalg.cond(tangent)),geometric_jet_error_estimate=fine_error,
        step=args.jet_step,seconds=perf_counter()-started,
        metric_first_norm=float(np.linalg.norm(modal[4])),metric_second_norm=float(np.linalg.norm(modal[5])),
        potential_cubic_norm=float(np.linalg.norm(modal[2])),potential_quartic_norm=float(np.linalg.norm(modal[3])),
        full_internal_vs_rectilinear_fundamental_errors_cm=(result.fundamentals_cm-np.asarray(raw['fundamentals_cm'])).tolist(),
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (high,args.mass_reference,args.case/'field.npz',args.case/'dipole.npz',chart,Path(__file__))})
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
