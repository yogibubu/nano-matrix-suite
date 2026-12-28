"""Complete the actual two-stretch DVR tangent space using frozen field jets.

This removes the invalid identification of a physical two-stretch surface
with a single stable normal mode. It does not assert sector independence or
produce a molecular rate by multiplying independent partition functions.
"""
import hashlib
import json
import numpy as np
from scipy.linalg import null_space

from qualify_pas_hch4 import ARCHIVE, KANG, serial
from hch4_published_primary import PublishedPrimary, DIRECTORY, REPORT, MASSES
from h_ch4_internal_path import rigid_basis
from hch4_statistical_fields import intrinsic_restriction
from matrix_trinity.active_bath_partition import complete_active_frame, linear_rechart_packet
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.transition_state_coordinates import modalize_transition_state
from qualify_pas_hch4 import CM_PER_HARTREE


def active_tangents(source, xyz, step=1e-5):
    r1 = np.linalg.norm(xyz[0]-xyz[1]); r2 = np.linalg.norm(xyz[5]-xyz[0])
    q = r2-r1
    v = r1+r2-np.sqrt(q*q+1.4**2)-.7-source.old_v(q, 0.)
    s = q+source.mixing(q)*v
    base = source.xyz(s, v)
    centered = xyz-np.average(xyz, axis=0, weights=MASSES)
    canonical = base-np.average(base, axis=0, weights=MASSES)
    u, _, vh = np.linalg.svd(canonical.T @ (MASSES[:, None]*centered))
    sign = np.eye(3); sign[-1, -1] = np.linalg.det(u @ vh)
    rotation = u @ sign @ vh
    residual = float(np.max(abs(canonical @ rotation-centered)))
    jacobian = np.stack([(source.xyz(s+step,v)-source.xyz(s-step,v))/(2*step),
                         (source.xyz(s,v+step)-source.xyz(s,v-step))/(2*step)], axis=-1)
    weighted = np.einsum('iaj,ab->ibj',jacobian,rotation).reshape(18,2)
    weighted *= np.repeat(np.sqrt(MASSES),3)[:,None]
    rigid = np.linalg.qr(rigid_basis(xyz, MASSES), mode='reduced')[0]
    weighted -= rigid @ (rigid.T @ weighted)
    return weighted, residual


def run():
    source = PublishedPrimary(); records = []
    for path in sorted((REPORT/'complete_hch4_fields').glob('node_*.npz')):
        row = dict(np.load(path)); xyz = row['xyz']
        active, geometry_error = active_tangents(source, xyz)
        vibration = null_space(rigid_basis(xyz, MASSES).T)
        part = complete_active_frame(vibration, active)
        stable = row['mass_weighted_vectors']
        weights = np.sum((stable.T @ part.active)**2, axis=1)
        dominant = int(np.argmax(weights))
        records.append(dict(arc_A_sqrt_amu=float(row['arc']),
            geometry_alignment_residual_A=geometry_error,
            active_bath_orthogonality_error=float(np.max(abs(part.active.T @ part.bath))),
            full_space_resolution_error=float(np.max(abs(
                part.active @ part.active.T + part.bath @ part.bath.T - vibration @ vibration.T))),
            stable_mode_weights_in_active_plane=weights,
            largest_stable_mode_index=dominant,
            stable_weight_outside_largest_mode=float(weights.sum()-weights[dominant])))

    # At the TS, all twelve-coordinate jets are archived. Rechart the ENTIRE
    # field before taking a constrained bath. This retains active/bath cubic,
    # quartic and metric cross terms in the saved full packet.
    row = dict(np.load(REPORT/'complete_hch4_fields/node_+0.000000000.npz'))
    archive = np.load(ARCHIVE)
    modes = archive['internal_0_vectors']; frequencies = archive['internal_0_frequencies']
    tangents, geometry_error = active_tangents(source, row['xyz'])
    part = complete_active_frame(modes, tangents)
    displacement = np.sqrt(abs(frequencies)/KANG)[:,None]*part.rotation
    packet = dict(hessian=archive['internal_0_H'],
        cubic=archive['internal_0_acquired_C'], quartic=archive['internal_0_complete_Q'],
        G=archive['internal_0_full_G'], G1=archive['internal_0_full_G1'],
        G2=archive['internal_0_full_G2'], scalar=archive['internal_0_full_scalar'])
    transformed = linear_rechart_packet(packet, displacement)
    restored = linear_rechart_packet(transformed, np.linalg.inv(displacement))
    roundtrip = {k: float(np.max(abs(restored[k]-packet[k]))/max(1.,np.max(abs(packet[k]))))
                 for k in ('hessian','cubic','quartic','G','G1','G2')}
    def saddle_field(data):
        return SonicVPT2Input(data['hessian']/CM_PER_HARTREE,
            data['cubic']/CM_PER_HARTREE,data['quartic']/CM_PER_HARTREE,
            data['G'],data['G1'],data['G2'],float(data['scalar']),'complete')
    before = modalize_transition_state(saddle_field(packet))[0]
    after = modalize_transition_state(saddle_field(transformed))[0]
    frequency_error = float(np.max(abs(before-after)))
    bath = intrinsic_restriction(transformed, range(2,12))
    hdc = solve_sonic_hdcpt2(bath, temperatures_K=(250.,300.,500.,1000.),partition_model='oscillator')
    ground = anharmonic_zero_point_energy(bath)
    naive = intrinsic_restriction(packet, [i for i in range(12) if i not in (0,8)])
    naive_ground = anharmonic_zero_point_energy(naive)
    np.savez_compressed(DIRECTORY/'primary_complement_fields.npz', **transformed,
        displacement=displacement, active_cartesian=part.active, bath_cartesian=part.bath,
        bath_harmonic_frequencies_cm=hdc.harmonic_frequencies_cm,
        bath_fundamentals_cm=hdc.fundamentals_cm, bath_x_matrix_cm=hdc.x_matrix_cm,
        bath_PT_zero_point_cm=ground['zero_point_cm'])
    result = dict(scope='exact local complement of the actual two-stretch surface; frozen TS field rechart',
        frozen_force_field_archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        published_PES_source_sha256=source.geometry_control['CBE_source_sha256'],
        active_dimension=2,bath_dimension=10,reactive_plus_transverse_dimension=12,
        path_records=records, TS_geometry_alignment_residual_A=geometry_error,
        TS_old_mode_weights_in_active_plane=np.sum((modes.T @ part.active)**2,axis=1),
        tensor_roundtrip_relative_errors=roundtrip,
        full_signed_harmonic_spectrum_invariance_error_cm=frequency_error,
        active_bath_harmonic_cross_hessian_norm=float(np.linalg.norm(transformed['hessian'][:2,2:])),
        bath_harmonic_frequencies_cm=hdc.harmonic_frequencies_cm,
        bath_fundamentals_cm=hdc.fundamentals_cm,
        bath_resonance_free_PT_zero_point_cm=ground['zero_point_cm'],
        naive_drop_normal_mode_8_bath_PT_zero_point_cm=naive_ground['zero_point_cm'],
        bath_PT_origin_change_from_correct_complement_cm=(ground['zero_point_cm']
            -naive_ground['zero_point_cm']),
        retained_full_active_bath_cubic_quartic_and_metric_jets=True,
        local_partition_qualified=bool(max(roundtrip.values())<1e-10 and geometry_error<1e-8 and frequency_error<1e-7
            and max(r['active_bath_orthogonality_error'] for r in records)<1e-10),
        only_first_geometry_jet_matched_to_the_DVR_at_TS=True,
        nonlinear_active_chart_terms_still_required_for_a_full_operator=True,
        independent_bath_convolution_authorized=False,
        earlier_normal_mode_factorization_control_not_a_same_partition_control=True,
        path_derivatives_of_the_rotated_bath_not_yet_assembled=True,
        conditional_transmission_not_yet_computed=True,
        complete_molecular_rate_qualified=False,new_electronic_calculations=0)
    (DIRECTORY/'primary_complement_qualification.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    print(json.dumps(serial({k:v for k,v in result.items() if k!='path_records'}),indent=2))
    if not result['local_partition_qualified']:
        raise ValueError('the primary/bath coordinate partition did not qualify')
    return result


if __name__=='__main__':
    run()
