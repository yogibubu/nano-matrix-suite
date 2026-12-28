"""Connect resolved VRC capture to the resident two-channel E,J master equation.

The electronic state is a scalar doublet surface. Fragment rotation in the
capture integral is semiclassical; the tight and well rotor blocks retain the
original quantum levels. Electronic fine structure is an explicit separable
asymptotic spectrum, not an additional magnetic multiplier.
"""
import argparse,json,pickle
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from qualify_rigid_water import verify_host,save


def run(a):
    host=verify_host()
    from matrix_trinity.mixed_statistical import occupation_shells
    from matrix_rovib.resolved_statistics import assemble_internal_counts
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    from matrix_kinetics.master_equation.xyzin import load_request
    from matrix_kinetics.master_equation.workflow import run_request
    from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp
    from matrix_kinetics.vrc_resolved import rigid_partition_per_cm3
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from qualify_oh_ch3oh_stationary import MASS
    a.output.mkdir(parents=True,exist_ok=True)
    source=load_request(a.reference_request);job=a.molecular/'complete_rates_input';de=a.step;maximum=22000.
    internal_path=a.output/f'reactant_internal_de{de:g}.npz'
    if internal_path.exists():counts=np.load(internal_path)['counts']
    else:
        model=pickle.loads((job/'electronic_reference/revDSD_jun_cc_pVTZ/methanol/native_anharmonic_field/HDC_model.pickle').read_bytes())
        states=np.array(list(occupation_shells(11,6)),int);energies=model.energies(states)-model.zero_point_cm
        z=np.load(job/'output/revdsd_rate_sectors/methanol/WL_DOS.npz');edges=z['energy_bin_edges_cm'];bins=np.minimum(np.searchsorted(edges,energies,side='right')-1,len(z['density_of_states'])-1)
        if np.any(bins<0):raise ValueError('unqualified negative reactant excitation')
        hist=np.bincount(bins,minlength=len(z['density_of_states']));weights=z['density_of_states'][bins]/hist[bins]
        torsion=np.load(job/'output/revdsd_DVR/methanol/C_O/spectrum.npz')['levels_cm']
        oh=pickle.loads((job/'output/rate_assembly/OH/HDC_model.pickle').read_bytes());v=np.arange(5)[:,None]
        oh_levels=oh.energies(v)-oh.zero_point_cm
        counts=assemble_internal_counts(energies,weights,bin_width_cm=de,maximum_energy_cm=maximum,
            extra_spectra=[(torsion-torsion[0],np.ones(len(torsion))/3),
                (oh_levels,np.ones(len(oh_levels))),([0.,126.18],[1.,1.])])
        np.savez_compressed(internal_path,counts=counts)
    binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(a.coordinates),
        read_gic_definition_from_xyzin(a.coordinates),MASS,[4.,8.])
    temperatures=[200.,298.,500.];axis_internal=np.arange(len(counts))*de
    logq=np.array([logsumexp(np.log(counts[counts>0])-1.4387768775039338*axis_internal[counts>0]/t)for t in temperatures])
    factorized_logD=np.log(rigid_partition_per_cm3(*binding.fragments,temperatures))+logq
    # Preserve the molecular SCT--SCTST partition, including coupled OH
    # rovibronic levels. Internal counts convolved with the semiclassical
    # entrance do not replace that native thermal normalization.
    from matrix_kinetics.master_equation.capture_matching import inherit_reactant_partition
    native_request=dict(source,temperatures_K=temperatures)
    native_request=inherit_reactant_partition(native_request,source,
        provenance=dict(source_request_sha256=__import__('hashlib').sha256(a.reference_request.read_bytes()).hexdigest()))
    logD=np.asarray(native_request['capture']['reactant_log_partition_per_cm3'])
    states=np.load(a.statistics/'well_EJ.npz')
    # The density archive uses the separated electronic origin; the acquired
    # network uses the separated rovibronic ground. Apply the declared
    # reference difference to every well level, never adjust a rate.
    common_ground=float(source['provenance']['complex_ground_relative_reactants_cm'])
    origin_shift=common_ground-float(states['origin_cm'])
    axis=states['energy_cm']+origin_shift;density=states['counts'];j=states['j']
    if abs((axis[1]-axis[0])-de)>1e-8:raise ValueError('same state and request grain required')
    active=density>0;ej=np.broadcast_to(axis,density.shape)[active];jj=np.broadcast_to(j[:,None],density.shape)[active]
    width=np.full(len(ej),de);np.broadcast_to(np.arange(len(axis)),density.shape)[active]
    cap=np.load(a.capture/'resolved_flux.npz');ce=cap['energy_cm'];cj=cap['j'];raw=cap['crp']
    target_crp=np.zeros_like(density)
    for index,label in enumerate(j):
        cindex=np.flatnonzero(cj==label)
        if not len(cindex):raise ValueError('capture must cover every retained physical J')
        resampled=np.interp(axis_internal,ce,raw[cindex[0]],left=0.,right=0.)
        curve=convolve_discrete_measure(resampled,de,axis_internal[counts>0],counts[counts>0],algorithm='positive_direct')
        target_crp[index]=average_resolved_crp(np.arange(len(curve))*de,curve,axis,np.full(len(axis),de),closed_below_support=True)
    # N(E,J) for each tight bottleneck is reconstructed only from unsummed
    # rotor records. The common E origin is the archived reaction-core one.
    channels=[]
    for label,name in [('methanol_CH','H2O+CH2OH'),('methanol_OH','H2O+CH3O')]:
        z=np.load(a.statistics/(label+'_EJ.npz'));values=np.zeros_like(density)
        for index,angular in enumerate(j):
            zi=np.flatnonzero(z['j']==angular)
            if not len(zi):raise ValueError('tight flux must cover every well J')
            values[index]=average_resolved_crp(z['energy_cm'],z['crp'][zi[0]],axis,np.full(len(axis),de),closed_below_support=True)
        channels.append(dict(name=name,well='RC',crp=values[active].tolist()))
    source['wells']=[dict(well='RC',energy_cm=ej.tolist(),width_cm=width.tolist(),
        log_counts=np.log(density[active]).tolist(),J=jj.tolist(),included_sectors=['SAM','LAM','rotation'])]
    source['product_channels']=channels
    source['capture']['crp']=target_crp[active].tolist()
    source['capture']['reactant_log_partition_per_cm3']=logD.tolist()
    source['temperatures_K']=temperatures;source['pressures_Pa']=[100.,1e5,1e8]
    source['mode']='numerical_diagnostic'
    source['execution']=dict(workers=1,threads_per_worker=1,cpu_budget=1,
        checkpoint_directory=str(a.output/'checkpoints'))
    # Keep the acquired collision model. Optional angular transfer is an
    # explicitly declared sensitivity case, not a fitted molecular parameter.
    for parameters in source['well_bath_parameters'].values():
        for collision in parameters.values():
            collision['angular_frequency_fraction']=a.angular_fraction
            collision['angular_width']=5.
    source['provenance'].update(capture='anisotropic E,total-J VRC on fitted source PES',
        angular_momentum='semiclassical capture shells; exact unsummed well/tight rotor blocks',
        reactants='frozen-WL SAM through six quanta, torsional DVR and OH vibrational/fine-structure spectra',
        angular_collision_sensitivity=a.angular_fraction,source_evaluations=0,
        well_electronic_to_rovibronic_origin_shift_cm=origin_shift,
        electronic_calibration='archived composite tight barriers; analytic source capture; no MC-PDFT fit')
    source['provenance']['native_reactant_partition']=native_request['provenance']['native_reactant_partition']
    source['provenance']['factorized_partition_diagnostic_log_difference']=(factorized_logD-logD).tolist()
    save(a.output/'request.json',source)
    if a.angular_fraction==0:
        from matrix_kinetics.master_equation.angular_blocks import run_independent_angular_capture
        result=run_independent_angular_capture(source)
    else:
        result=run_request(source)
    save(a.output/'result.json',result)
    print(json.dumps(dict(host=host,state_count=len(ej),rows=result['rows']),default=str),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('molecular','statistics','capture','coordinates','reference-request','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--step',type=float,default=40.);p.add_argument('--angular-fraction',type=float,default=0.)
    run(p.parse_args())
