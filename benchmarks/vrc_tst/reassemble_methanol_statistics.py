"""Retain the original unsummed rotor labels in the acquired molecular data.

Rebuilds the internal density with existing statistical owners and cached DVR
levels. No PES, Hessian, electronic or DVR acquisition is repeated.
"""
import argparse,json,pickle
from pathlib import Path
import numpy as np
from qualify_rigid_water import verify_host,save


def original_rotor_labels(weights):
    # The archived rotor owner writes exactly (2J+1)/sigma for each state,
    # starting with the single J=0 state. This is an unsummed level record,
    # not a decomposition of a thermally averaged or J-summed curve.
    weights=np.asarray(weights,float)
    j=(weights/weights[0]-1)/2
    if np.any(abs(j-np.rint(j))>1e-10) or np.any(j<0):
        raise ValueError('archived rotor weights do not identify its declared J blocks')
    for label in np.unique(j):
        if np.sum(j==label)!=2*label+1:
            raise ValueError('incomplete unsummed asymmetric-rotor block')
    return j.astype(int)


def run(a):
    host=verify_host()
    from matrix_rovib.resolved_statistics import assemble_internal_counts,convolve_resolved_rotation
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    from matrix_trinity.mixed_statistical import occupation_shells
    a.output.mkdir(parents=True,exist_ok=True)
    root=a.molecular;folder=root/'output/master_equation/complex_12SAM'
    model=pickle.loads((folder/'HDC_model.pickle').read_bytes())
    matched=pickle.loads((folder/'matched_partition.pickle').read_bytes())
    states=np.array(list(occupation_shells(12,matched['maximum_explicit_quanta'])),int)
    energies=model.energies(states)-model.zero_point_cm
    weight=np.load(folder/'frozen_WL_measure.npz')['weights'].mean(axis=0)
    extra=[]
    for label in ('C_O','OH_orientation'):
        levels=np.load(root/'output/master_equation/complete_complex_density'/(label+'_12SAM_DVR.npz'))['levels_cm']
        extra.append((levels-levels[0],np.full(len(levels),1/3 if label=='C_O' else 1.)))
    for label in ('fragment_separation','fragment_COM_azimuth','fragment_COM_polar','second_OH_tilt'):
        levels=np.load(root/'output/master_equation/soft_motions'/(label+'_DVR.npz'))['levels_cm']
        extra.append((levels-levels[0],np.ones(len(levels))))
    cache=a.output/f'internal_de{a.step:g}.npz'
    if cache.exists():internal=np.load(cache)['counts']
    else:
        internal=assemble_internal_counts(energies,weight,bin_width_cm=a.step,maximum_energy_cm=a.maximum,
            tail_anchor_energies_cm=model.energies(matched['tail_anchor_states'])-model.zero_point_cm,
            tail_gaps_cm=np.where(np.isfinite(matched['tail_frequencies_cm']),
                matched['tail_frequencies_cm'],np.inf),extra_spectra=extra)
        np.savez_compressed(cache,counts=internal)
    rotation=np.load(root/'complete_rates_input/output/rate_assembly/RC/quantum_rotor.npz')
    j=original_rotor_labels(rotation['weights']); keep=j<=a.jmax
    labels,density=convolve_resolved_rotation(internal,a.step,rotation['energies_cm'][keep],rotation['weights'][keep],j[keep],maximum_bins=len(internal))
    full=convolve_discrete_measure(internal,a.step,rotation['energies_cm'][keep],rotation['weights'][keep],algorithm='positive_direct')[:len(internal)]
    error=float(np.max(abs(density.sum(axis=0)-full))/np.max(full))
    stat=json.loads((root/'output/master_equation/complete_complex_density/statistics.json').read_text());origin=stat['common_ground_cm']
    axis=np.arange(len(internal))*a.step
    np.savez_compressed(a.output/'well_EJ.npz',excitation_energy_cm=axis,energy_cm=axis+origin,j=labels,counts=density,origin_cm=origin)
    controls={};temperatures=np.array([200.,298.,500.]);beta=1.4387768775039338/temperatures
    q=np.array([np.sum(density*np.exp(-b*axis)) for b in beta])
    source_t=np.array(stat['temperatures_K']);source_q=np.array(stat['complete_internal_log_partition'])
    for t,qq in zip(temperatures,q):
        if t in source_t:
            source=source_q[np.flatnonzero(source_t==t)[0]]
            controls[str(t)]=float(np.exp(np.log(qq)-beta[np.flatnonzero(temperatures==t)[0]]*stat['internal_ground_cm']-source)-1)
    for name,method in [('methanol_CH',1),('methanol_OH',0)]:
        packet=pickle.loads((a.tight/'inputs'/(name+'.pickle')).read_bytes());d=packet['data']
        z=np.load(a.tight/'results'/(name+'_de2p5')/'statistical_spectra.npz')
        de=float(z['energy_cm'][1]-z['energy_cm'][0]);curve=z['cumulative_probability'][method].copy()
        applied=json.loads(str(z['extra_sector_labels']))
        for sector in d.get('extra_spectral_sectors',()):
            if sector.get('label','discrete') not in applied:continue
            curve=convolve_discrete_measure(curve,de,sector['energies_cm'],sector['weights'],algorithm='positive_direct')
        originalj=original_rotor_labels(d['rotation_weights']);selected=originalj<=a.jmax
        jl,flux=convolve_resolved_rotation(curve,de,np.array(d['rotation_energy'])[selected],
            np.array(d['rotation_weights'])[selected],originalj[selected])
        old=z['rovibrational_cumulative_probability'][method]
        expected=np.zeros(flux.shape[1]);expected[:min(len(old),len(expected))]=old[:len(expected)]
        comparison=min(len(old),flux.shape[1]);den=max(float(max(old)),1.)
        controls[name+'_finite_J_full_archive_difference']=float(max(abs(flux.sum(axis=0)[:comparison]-old[:comparison]))/den)
        from scipy.integrate import trapezoid
        axis_new=np.arange(flux.shape[1])*de
        axis_old=z['rotated_excitation_cm']
        controls[name+'_thermal_Jsum_relative_difference']=[float(
            trapezoid(flux.sum(axis=0)*np.exp(-b*axis_new),axis_new)/
            trapezoid(old*np.exp(-b*axis_old),axis_old)-1)for b in beta]
        # Original network uses excitation measured from the archived common
        # statistical origin; preserve that convention and test its sum.
        axis_flux=np.arange(flux.shape[1])*de
        np.savez_compressed(a.output/(name+'_EJ.npz'),energy_cm=axis_flux,j=jl,crp=flux)
        print(name,'resolved',flux.shape,flush=True)
    save(a.output/'summary.json',dict(host=host,step_cm=a.step,maximum_excitation_cm=a.maximum,Jmax=a.jmax,
        density_Jsum_relative_error=error,canonical_grid_relative_difference=controls,
        new_electronic_jobs=0,new_source_evaluations=0,new_DVR_diagonalizations=0,
        rotor_J_owner='original per-level (2J+1)/sigma weights; full asymmetric-top blocks checked',
        normalization='unchanged original rovibrational and electronic references'))
    print('density shape',density.shape,'controls',controls,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('molecular','tight','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--step',type=float,default=40.);p.add_argument('--maximum',type=float,default=22000.)
    p.add_argument('--jmax',type=int,default=200)
    run(p.parse_args())
