"""Reproducible native-chart checks on the existing frozen H+CH4 workspace.

Requires the previously qualified CBE source/geometry and frozen field archive.
This checks Hamiltonian coefficient functions, not a complete rate propagation.
"""
import hashlib
import json
import time
import numpy as np

from hch4_published_primary import PublishedPrimary, DIRECTORY, REPORT, MASSES, CM_KCAL
from hch4_primary_surface import native_function
from qualify_pas_hch4 import ARCHIVE, serial
from matrix_trinity.active_bath_partition import complete_active_frame
from matrix_trinity.native_active_bath import NativeActiveBathChart
from matrix_smith import write_reaction_path_build_sections_from_cartesian


def active_coordinates(source, xyz):
    r1 = np.linalg.norm(xyz[0]-xyz[1]); r2 = np.linalg.norm(xyz[5]-xyz[0])
    q = r2-r1
    v = r1+r2-np.sqrt(q*q+1.4**2)-.7-source.old_v(q,0.)
    return np.array([q+source.mixing(q)*v,v])


def prepare():
    source = PublishedPrimary()
    xyz = np.load(REPORT/'complete_hch4_fields/node_+0.000000000.npz')['xyz']
    a = active_coordinates(source,xyz)
    canonical = source.xyz(*a)
    original = xyz-np.average(xyz,axis=0,weights=MASSES)
    centered = canonical-np.average(canonical,axis=0,weights=MASSES)
    u,_,vh = np.linalg.svd(original.T @ (MASSES[:,None]*centered))
    correction = np.eye(3); correction[-1,-1] = np.linalg.det(u @ vh)
    rotation = u @ correction @ vh
    modes = np.load(ARCHIVE)['internal_0_vectors'].reshape(6,3,12)
    modes = np.einsum('iaj,ab->ibj',modes,rotation).reshape(18,12)
    h=1e-5
    tangent = np.stack([(source.xyz(*(a+h*axis))-source.xyz(*(a-h*axis)))/(2*h)
                        for axis in np.eye(2)],axis=-1)
    tangent -= np.einsum('iaj,i->aj',tangent,MASSES)[None,:,:]/MASSES.sum()
    part = complete_active_frame(modes,tangent.reshape(18,2)*np.repeat(np.sqrt(MASSES),3)[:,None])
    xyzfile = DIRECTORY/'native_chart_reference.xyz'
    xyzfile.write_text('6\nFrozen C3v channel\n'+'\n'.join(
        atom+' '+' '.join(map(str,row)) for atom,row in
        zip(['H','C','H','H','H','H'],canonical))+'\n')
    definition = write_reaction_path_build_sections_from_cartesian(
        xyzfile,DIRECTORY/'native_chart_reference.xyzin',symmetry_group='C3v')
    function = native_function(); counter=[0]
    def energy_gradient(position):
        counter[0]+=1
        energy,gradient=function(position)
        return energy-source.reference_kcal*CM_KCAL,gradient
    # The parent geometry is C1. A gauge depending on its tangent would lose
    # one degree of regularity; position-based transport preserves C1 and
    # retains the resulting mixed metric instead of declaring it zero.
    model = NativeActiveBathChart(definition,MASSES,lambda a:source.xyz(*a),part.bath,
        active_dimension=2,energy_gradient=energy_gradient,bath_gauge='reference_projected',
        chart_tolerance=1e-13)
    return source,model,counter


def run():
    started=time.monotonic();source,model,counter=prepare();records=[]
    paths=sorted((REPORT/'complete_hch4_fields').glob('node_*.npz'))
    for path in paths:
        row=dict(np.load(path));a=active_coordinates(source,row['xyz'])
        z=np.r_[a,np.zeros(10)]
        coefficient=model.hamiltonian_coefficients(z)
        metric=coefficient['contravariant_rovibrational_metric']
        records.append(dict(arc=float(row['arc']),**model.frame_control(a),
            potential_cut_error_cm=float(coefficient['potential']-source.potential(*a)),
            minimum_full_metric_eigenvalue=float(np.linalg.eigvalsh(metric)[0]),
            primary_covariant_metric_error=float(np.max(abs(
                np.linalg.inv(metric)[:2,:2]*.529177210903**2-source.metric(*a))))))
    # Test forces off the backbone. Use a non-knot active position so the
    # independent central difference does not straddle a C1 interpolation join.
    z=np.r_[.123,.234,np.linspace(-.015,.015,10)]
    _,gradient=model.energy_and_gradient(z);step=2e-5
    numerical=np.array([(model.energy_gradient(model.geometry(z+step*axis))[0]
                         -model.energy_gradient(model.geometry(z-step*axis))[0])/(2*step)
                        for axis in np.eye(12)])
    error=float(np.max(abs(gradient-numerical)))
    result=dict(scope='full nonlinear native chart and curved-measure Hamiltonian coefficients; no scattering propagation',
        bath_gauge=model.bath_gauge,points=records,
        maximum_native_force_error_cm_per_coordinate=error,
        force_error_relative_to_largest_component=error/max(1.,float(np.max(abs(gradient)))),
        displaced_bath_full_metric_minimum_eigenvalue=float(np.linalg.eigvalsh(model.rovibrational_metric(z))[0]),
        all_12_vibrations_and_3_rotations_retained=True,
        full_volume_and_rotation_cross_terms_retained=True,
        analytic_PES_evaluations=counter[0]+source.calls,new_electronic_calculations=0,
        frozen_force_field_archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        PES_source_sha256=source.geometry_control['CBE_source_sha256'],
        elapsed_seconds=time.monotonic()-started,complete_molecular_rate_qualified=False)
    result['native_chart_qualified']=bool(len(records)==30
        and max(abs(r['potential_cut_error_cm']) for r in records)<1e-6
        and max(r['primary_covariant_metric_error'] for r in records)<1e-6
        and min(r['minimum_full_metric_eigenvalue'] for r in records)>0 and error<.01)
    (DIRECTORY/'native_chart_validation.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='points'},indent=2))
    if not result['native_chart_qualified']:
        raise ValueError('native active/bath coefficient qualification failed')
    return result


if __name__=='__main__':
    run()
