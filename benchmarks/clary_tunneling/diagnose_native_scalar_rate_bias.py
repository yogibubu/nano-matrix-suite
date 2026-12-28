"""Matched component substitutions to explain the native scalar rate bias.

No potential fitting, source acquisition or kinetic parameter adjustment.
Every substituted input passes through the same complete statistical owner.
"""
import json,socket
import numpy as np
from dataclasses import replace
from compute_reference_lam_rates import input_data,source_path,ROOT,DEST,serial
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from matrix_kinetics.rates import HC_OVER_KB_CM_K

FOLDERS={
    'OH_CH4':ROOT/'docs/reports/oh_ch4_valence_calibration_20261026/local_native_partition_smith',
    'H_NH3':ROOT/'docs/reports/nh3_native_scalar_qualification_20261026'}


def rows(folder):
    manifest=json.loads((folder/'fields.json').read_text())
    return sorted([dict(np.load(ROOT/r['file'])) for r in manifest['nodes']],key=lambda r:float(r['arc']))


def diagnose(case):
    folder=FOLDERS[case];d=input_data(case)
    lam0=d['extra_spectral_sectors'][0]['ground_included_in_source_cm'] if d['extra_spectral_sectors'] else 0.
    d['A']=d['A']+lam0;d['model']=replace(d['model'],zero_point_cm=d['model'].zero_point_cm+lam0)
    reference_path=d['path'];reference_values=d['values'].copy()
    fitted_path,fitted_values,_=source_path(case,d['states'],fields_directory=folder/'path_fields')
    reference=rows(DEST/case/'owner_aligned_fields');fitted=rows(folder/'path_fields')
    arcs=np.array([float(r['arc']) for r in reference])
    if not np.array_equal(arcs,[float(r['arc']) for r in fitted]):raise ValueError('identical path support required')
    electronic=np.array([float(m['electronic_cm']-r['electronic_cm']) for r,m in zip(reference,fitted)])
    vacuum=(fitted_values[:,0]-reference_values[:,0])-electronic
    excitation=(fitted_values-fitted_values[:,[0]])-(reference_values-reference_values[:,[0]])
    variants={
        'reference':(reference_path,reference_values),
        'electronic_only':(reference_path,reference_values+electronic[:,None]),
        'vacuum_only':(reference_path,reference_values+vacuum[:,None]),
        'excitation_only':(reference_path,reference_values+excitation),
        'all_potential_only':(reference_path,fitted_values),
        'mass_only':(fitted_path,reference_values),
        'full_fit':(fitted_path,fitted_values)}
    delta=fitted_values-reference_values
    variants['entrance_potential_only']=(reference_path,reference_values+delta*(arcs<0)[:,None])
    variants['exit_potential_only']=(reference_path,reference_values+delta*(arcs>0)[:,None])
    repaired=fitted_values.copy()
    # Diagnostic replacement by an already withheld point, never a new fit.
    midpoint=np.isclose(arcs,.3)
    repaired[midpoint]=reference_values[midpoint]
    variants['restore_exit_midpoint_reference']=(fitted_path,repaired)
    report=dict(case=case,temperatures_K=d['T'],units=d['units'],rates={},ratios={},
        changed_kinetic_parameters=False,new_source_points=0,
        diagnostic='component substitution; percentages need not add because rates depend nonlinearly on the inputs')
    mass0=reference_path.effective_mass_ratio;mass1=fitted_path.effective_mass_ratio
    report['path_differences']=[dict(arc=float(s),electronic_cm=float(el),vacuum_cm=float(z),
        ground_adiabatic_cm=float(el+z),reference_mass=float(m0),fitted_mass=float(m1),
        mass_relative_difference=float(m1/m0-1)) for s,el,z,m0,m1 in zip(arcs,electronic,vacuum,mass0,mass1)]
    report['finite_ground_leads']={label:dict(left_cm=float(v[0,0]),right_cm=float(v[-1,0]),
        reactive_floor_cm=float(max(v[0,0],v[-1,0],d['R0'])),reactant_ground_cm=float(d['R0']))
        for label,v in [('reference',reference_values),('fit',fitted_values)]}
    def save():(folder/'rate_bias_diagnosis.json').write_text(json.dumps(serial(report),indent=2)+'\n')
    for label,(path,values) in variants.items():
        cache=folder/('bias_'+label+'.json')
        if cache.exists():result=json.loads(cache.read_text())
        else:
            d['path']=path;d['values']=values
            e,table,_=compute_spectra(d,only_hybrid=True)
            result=complete_statistics(d,e,table,save_spectra=False)
            cache.write_text(json.dumps(serial(result),indent=2)+'\n')
        rates=np.asarray(result['rates'])[0];report['rates'][label]=rates
        report['ratios'][label]=rates/report['rates']['reference']
        save();print('BIAS_COMPONENT',case,label,report['ratios'][label],flush=True)
    report['equivalent_thermal_energy_cm']=np.log(report['ratios']['full_fit'])*d['T']/HC_OVER_KB_CM_K
    report['mass_potential_log_interaction']=np.log(report['ratios']['full_fit'])-np.log(report['ratios']['mass_only'])-np.log(report['ratios']['all_potential_only'])
    cached=np.array(json.loads((folder/'complete_rate_comparison.json').read_text())['rates']['native_partition'])
    report['full_fit_vs_existing_rate_relative_difference']=report['rates']['full_fit']/cached-1
    # Direct ground-channel action at the reference thermal-flux maxima.
    # Full rates above retain every channel and the complete statistical owner.
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    from matrix_kinetics.switched_continuation import SwitchedPathContinuation
    from matrix_kinetics.quartic_path_core import constant_mass_coordinate
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    from compute_hch4_comparison import uniform_probabilities,_grid
    core=ActionEquivalentEckartCore(float(d['A'][0]),float(d['B'][0]),float(d['C'][0]))
    curves=[]
    for path,values in [(reference_path,reference_values),(fitted_path,fitted_values)]:
        path=replace(path,adiabatic_potential_cm=values[:,0],allow_endpoint_maximum=True)
        continuation=SwitchedPathContinuation(path,core)
        grid=_grid(np.r_[constant_mass_coordinate(path),0.,-np.array(continuation.windows[0]),continuation.windows[1]],4)
        probabilities=uniform_probabilities(grid,continuation.potential(grid),d['energies'],np.sqrt(2/kinetic_scale_cm()))
        probabilities[d['energies']<=max(values[0,0],values[-1,0],d['R0'])]=0.
        curves.append(probabilities)
    report['ground_channel_actions_at_reference_flux_maximum']=[]
    for temperature in (200.,300.):
        flux=curves[0]*np.exp(-HC_OVER_KB_CM_K/temperature*(d['energies']-d['R0']))
        i=int(np.argmax(flux));p0,p1=[p[i] for p in curves]
        if not (0<p0<1 and 0<p1<1):raise ValueError('common open channel action required')
        report['ground_channel_actions_at_reference_flux_maximum'].append(dict(T_K=temperature,
            energy_cm=float(d['energies'][i]),reference_probability=float(p0),fitted_probability=float(p1),
            reference_action=float(.5*np.log((1-p0)/p0)),fitted_action=float(.5*np.log((1-p1)/p1))))
    save();return report


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or list(FOLDERS):diagnose(case)
