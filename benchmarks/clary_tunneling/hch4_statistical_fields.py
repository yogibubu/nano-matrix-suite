"""Bound-fragment thermochemistry from the closed native CBE field archive.

The intrinsic restricted inverse metric is the inverse of the restricted
covariant metric, never a slice of the parent contravariant metric. Its
Podolsky scalar is recomputed in the same convention as the archived owner.
This prepares statistical inputs; it does not assert sector independence.
"""
import json
import numpy as np
from qualify_pas_hch4 import REPORT, CM_PER_HARTREE, SonicVPT2Input, KANG, BOHR_ANG
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from hch4_primary_surface import DIRECTORY


def intrinsic_restriction(packet, active):
    active = np.asarray(active, int)
    g = packet['G']; g1 = packet['G1'][:,:,active]
    g2 = packet['G2'][:,:,active][:,:,:,active]
    cov = np.linalg.inv(g)
    c1 = np.stack([-cov @ g1[:,:,i] @ cov for i in range(len(active))], axis=-1)
    c2 = np.empty(g2.shape)
    for i in range(len(active)):
        for j in range(len(active)):
            c2[:,:,i,j] = (cov@g1[:,:,i]@cov@g1[:,:,j]@cov
                +cov@g1[:,:,j]@cov@g1[:,:,i]@cov-cov@g2[:,:,i,j]@cov)
    sub = np.ix_(active,active)
    cov = cov[sub]; c1 = c1[active][:,active]; c2 = c2[active][:,active]
    g = np.linalg.inv(cov)
    g1 = np.stack([-g @ c1[:,:,i] @ g for i in range(len(active))], axis=-1)
    g2 = np.empty(c2.shape)
    for i in range(len(active)):
        for j in range(len(active)):
            g2[:,:,i,j] = (g@c1[:,:,i]@g@c1[:,:,j]@g+g@c1[:,:,j]@g@c1[:,:,i]@g-g@c2[:,:,i,j]@g)
    dl = -np.einsum('ab,bai->i',cov,g1)
    ddl = np.empty((len(active),len(active)))
    for i in range(len(active)):
        for j in range(len(active)):
            ddl[i,j] = np.trace(cov@g1[:,:,j]@cov@g1[:,:,i])-np.trace(cov@g2[:,:,i,j])
    divergence = sum(g1[i,j,i]*dl[j]+g[i,j]*ddl[i,j] for i in range(len(active)) for j in range(len(active)))
    scalar = KANG/BOHR_ANG**2*(divergence/8+dl@g@dl/32)
    h = packet['hessian'][sub]/CM_PER_HARTREE
    c = packet['cubic'][np.ix_(active,active,active)]/CM_PER_HARTREE
    q = packet['quartic'][np.ix_(active,active,active,active)]/CM_PER_HARTREE
    return SonicVPT2Input(h,c,q,g,g1,g2,float(scalar),'semidiagonal_model')


def run():
    directory = REPORT/'complete_hch4_fields'
    temperatures = (200.,250.,300.,400.,500.,600.,800.,1000.)
    records = []
    # Two independent archived separation controls. The external bending pair
    # is removed geometrically, leaving all nine bound methane vibrations.
    for arc in [3.6,4.]:
        packet = dict(np.load(directory/f'node_{arc:+.9f}.npz'))
        field = intrinsic_restriction(packet,range(2,11))
        result = solve_sonic_hdcpt2(field,temperatures_K=temperatures,partition_model='oscillator')
        ground = anharmonic_zero_point_energy(field)
        records.append(dict(arc_A_sqrt_amu=arc,bound_methane_modes=9,
            harmonic_frequencies_cm=result.harmonic_frequencies_cm.tolist(),
            fundamentals_cm=result.fundamentals_cm.tolist(),
            zero_point_cm=ground['zero_point_cm'],resonance_free_ground=ground,
            HDC_anchor_ground_not_used_as_absolute_origin_cm=float(result.zero_point_cm),
            x_matrix_cm=result.x_matrix_cm.tolist(),pseudopotential_cm=field.pseudopotential_cm))
    result = dict(scope='bound methane native HDC inputs; no external soft modes in bound thermochemistry',
        temperatures_K=temperatures,records=records,
        maximum_separation_frequency_change_cm=float(np.max(abs(np.array(records[0]['harmonic_frequencies_cm'])-records[1]['harmonic_frequencies_cm']))),
        separation_ZPE_change_cm=abs(records[0]['zero_point_cm']-records[1]['zero_point_cm']),
        new_electronic_calculations=0,statistical_separability_asserted=False,
        complete_molecular_rate_qualified=False)
    (DIRECTORY/'bound_reactant_hdc_inputs.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    run()
