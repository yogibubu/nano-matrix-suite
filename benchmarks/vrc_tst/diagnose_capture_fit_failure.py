"""Read-only source, radial-support and generalization failure audit.

No electronic calculation, fitting, point selection or criterion change is
performed. Every number comes from the existing packets and frozen models.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def stats(error,indices):
    values=np.asarray(error)[indices]
    return dict(energy_max=float(abs(values[:,0]).max()),gradient_max=float(abs(values[:,1:]).max()),
        energy_rms=float(np.sqrt(np.mean(values[:,0]**2))),
        gradient_rms=float(np.sqrt(np.mean(values[:,1:]**2))),
        failed_configurations=int(np.any(abs(values)>1e-4,axis=1).sum()))


def run(source,fit_root,output):
    host=host_identity()
    from scipy.linalg import cho_factor,cho_solve
    from matrix_core import atomic_json_write,sha256_file
    from matrix_pyscf.parameter_response import rigid_fragment_interaction
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    x,frames=data['xyz'],data['frames'];held=data['held'];train=np.setdiff1d(np.arange(len(x)),held)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    c=json.loads((source/'construction.json').read_text());groups=[np.array(g)-1 for g in c['fragment_atoms']]
    request=json.loads((source/'electronic/request.json').read_text())
    stage=json.loads((source/'fit_root_followed/stage.json').read_text())
    molecular=[j for j in request['jobs'] if j['role']!='separated_fragment']
    fragments=[j for j in request['jobs'] if j['role']=='separated_fragment']
    if data['ids'].tolist()!=[j['id'] for j in molecular]:raise ValueError('geometry/result row identities differ')
    expected_held=[i for i,j in enumerate(molecular) if j['role']=='excluded']
    if data['held'].tolist()!=expected_held:raise ValueError('held roles differ')
    packets={};identity_failures=[]
    for job in request['jobs']:
        path=source/'root_followed'/job['id']/'result.json';packet=json.loads(path.read_text())
        if sha256_file(path)!=stage['electronic_results_sha256'][job['id']] or packet['input']!=job:
            identity_failures.append(job['id'])
        packets[job['id']]=packet['result']
    source_energy=[];source_gradient=[];raw_gradient=[];metadata=[]
    refinement_energy=[];refinement_gradient=[]
    for i,job in enumerate(molecular):
        result=packets[job['id']]
        separated=[dict(atom_indices_zero_based=ix,coordinates_angstrom=f['coordinates_angstrom'],
            energy_hartree=packets[f['id']]['energy_pdft_hartree'],
            gradient_hartree_per_bohr=packets[f['id']]['gradient_pdft_hartree_per_bohr']) for ix,f in zip(groups,fragments)]
        e,g=rigid_fragment_interaction(result['energy_pdft_hartree'],result['gradient_pdft_hartree_per_bohr'],
            job['coordinates_angstrom'],separated)
        source_energy.append(e);source_gradient.append(g)
        raw_gradient.append(np.asarray(result['gradient_pdft_hartree_per_bohr']).ravel())
        for precision_stage in result['reference_force_precision'].get('stages',[]):
            if 'endpoint_energy_change_hartree' in precision_stage:
                refinement_energy.append(float(precision_stage['endpoint_energy_change_hartree']))
            if 'endpoint_force_change_hartree_per_bohr' in precision_stage:
                refinement_gradient.append(float(precision_stage['endpoint_force_change_hartree_per_bohr']))
        continuity=dict(result.get('reference_state_continuity',{}))
        if 'fixed_seed' in continuity:
            seed=continuity.pop('fixed_seed')
            continuity['fixed_seed_sha256']=hashlib.sha256(json.dumps(seed,sort_keys=True).encode()).hexdigest()
        metadata.append(dict(id=job['id'],role=job['role'],
            force_qualified=result['reference_force_precision']['qualified'],
            internally_stable=result['reference_internal_stability']['internally_stable'],
            root_changed=result.get('reference_root_selection',{}).get('changed',False),
            continuity=continuity))
    source_energy=np.array(source_energy);source_gradient=np.array(source_gradient)
    raw_gradient=np.array(raw_gradient)
    isolated_projection=np.einsum('nka,na->nk',frames,raw_gradient-source_gradient)
    raw_cartesian=raw_gradient.reshape(x.shape)
    source_check=dict(packet_identity_failures=identity_failures,
        energy_array_max_difference=float(abs(source_energy-data['energies'][:,0]).max()),
        gradient_array_max_difference=float(abs(source_gradient-data['gradients'][:,0]).max()),
        projection_max_difference=float(abs(np.einsum('nka,na->nk',frames,source_gradient)-data['derivatives'][:,0]).max()),
        geometry_max_difference=float(abs(x-np.array([j['coordinates_angstrom'] for j in molecular])).max()),
        frame_orthonormality_max_error=float(abs(frames@frames.transpose(0,2,1)-np.eye(frames.shape[1])).max()),
        held_roles_match=True,all_source_force_qualified=all(m['force_qualified'] for m in metadata),
        all_source_internally_stable=all(m['internally_stable'] for m in metadata),
        isolated_fragment_subtraction_projected_max=float(abs(isolated_projection).max()),
        raw_complex_net_force_component_max=float(abs(raw_cartesian.sum(1)).max()),
        raw_complex_torque_component_max_hartree_angstrom_per_bohr=float(abs(np.cross(x-x.mean(1)[:,None],raw_cartesian).sum(1)).max()),
        saved_refinement_energy_change_quantiles_50_90_100=np.quantile(refinement_energy,[.5,.9,1.]).tolist() if refinement_energy else None,
        saved_refinement_force_change_quantiles_50_90_100=np.quantile(refinement_gradient,[.5,.9,1.]).tolist() if refinement_gradient else None)
    field=PairResidualInteraction.from_dict(json.loads((fit_root/'selected_parent_field.json').read_text()))
    baseline=field.pair;physical=baseline.parent
    if np.any(physical.residual.coefficients!=0):raise ValueError('the physical reference must have zero outer residual')
    e,g,_,_=physical.pair.evaluate_arrays(x)
    physical_pred=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(x),-1))))
    radial_pred=baseline.predict_jets(x,frames);parent_pred=field.predict_jets(x,frames)
    final=np.load(fit_root/'final_scan_complete/predictions.npz')['prediction']
    levels={}
    for name,pred in (('physical',physical_pred),('fixed_radial_baseline',radial_pred),
                      ('radial_plus_intermediate',parent_pred),('final_completed',final)):
        levels[name]=dict(training=stats(pred-y,train),controls=stats(pred-y,held))
    active=np.zeros(len(x),bool);patches=[]
    for patch in baseline.patches:
        q=patch.chart.features(x);lo,hi=patch.electronic.record['radii'][0],patch.electronic.record['radii'][-1]
        mask=(q[:,0]>lo-patch.transition_width)&(q[:,0]<hi+patch.transition_width)&(np.linalg.norm(q[:,1:],axis=1)<patch.support)
        active|=mask
        patches.append(dict(training_active=int(mask[train].sum()),controls_active=int(mask[held].sum()),support=patch.support))
    delta=radial_pred-physical_pred
    radial_support=dict(geometrically_active_training=int(active[train].sum()),
        geometrically_active_controls=int(active[held].sum()),training_count=len(train),control_count=len(held),
        max_control_energy_contribution=float(abs(delta[held,0]).max()),
        max_control_gradient_contribution=float(abs(delta[held,1:]).max()),patches=patches)
    # Geometry-only feasibility of a shared radial reference. No new field
    # is constructed and no excluded electronic target enters these windows.
    contacts={int(row['facet_index']):row for row in c['attachment_records']}
    unique_lines=sorted({tuple(sorted(p.training_indices)) for p in baseline.patches})
    proposed_active=np.zeros(len(x),bool);proposed_windows=[]
    for line in unique_lines:
        owners=np.unique(data['owners'][list(line)])
        if len(owners)!=1:raise ValueError('radial reference has inconsistent attachment ownership')
        contact=contacts[int(owners[0])]
        if any(e['kind']!='ATOM' for e in contact['endpoints']):
            raise ValueError('this molecular geometry preview requires its declared atomic pivots')
        a,b=[int(e['identifier'])-1 for e in contact['endpoints']]
        radius=np.linalg.norm(x[:,b]-x[:,a],axis=1)
        lo,hi=float(radius[list(line)].min()),float(radius[list(line)].max());width=(hi-lo)/4
        mask=(radius>lo-width)&(radius<hi+width);proposed_active|=mask
        proposed_windows.append(dict(contact_id=contact['contact_id'],pivot_atoms_zero_based=[a,b],
            minimum=lo,maximum=hi,transition_width=width,controls_in_radial_window=int(mask[held].sum())))
    preview=dict(diagnostic_only=True,new_model_evaluated=False,windows=proposed_windows,
        training_in_union=int(proposed_active[train].sum()),controls_in_union=int(proposed_active[held].sum()))
    # Conditional linear sensitivity of the frozen residual to its input jets.
    residual=field.residual;K=residual.covariance(residual.points,residual.directions)
    scale=np.sqrt(np.maximum(np.diag(K),1e-30));correlation=K/scale[:,None]/scale[None,:]
    selection=json.loads((fit_root/'selection.json').read_text())['selected'];noise=selection['noise']
    eigen=np.linalg.eigvalsh((correlation+correlation.T)/2)
    factor=cho_factor(correlation+noise**2*np.eye(len(K)),lower=True)
    q,jac=field.chart.jets(x[held]);dq=np.einsum('nka,nap->nkp',frames[held],jac)
    query=residual.covariance(q,dq)
    weights=cho_solve(factor,(query/scale[None]).T).T/scale[None]
    perturbation=np.tile(np.r_[1e-8,np.full(frames.shape[1],1e-6)],len(train))
    sensitivity=(abs(weights)@perturbation).reshape(len(held),-1)
    sensitivity_checks=[]
    for label,columns in (('energy',np.array([0])),('gradient',np.arange(1,frames.shape[1]+1))):
        row,column=np.unravel_index(np.argmax(sensitivity[:,columns]),sensitivity[:,columns].shape)
        index=int(row*(frames.shape[1]+1)+columns[column])
        perturb=perturbation*np.sign(weights[index])
        delta_coefficients=cho_solve(factor,perturb/scale)/scale
        measured=float(query[index]@delta_coefficients);expected=float(abs(weights[index])@perturbation)
        if not np.isclose(measured,expected,rtol=1e-7,atol=1e-11):
            raise ValueError('linear sensitivity does not reproduce the native coefficient solve')
        sensitivity_checks.append(dict(component=label,expected=expected,coefficient_solve_response=measured,
                                       discrepancy=abs(measured-expected)))
    conditioning=dict(correlation_eigenvalue_min=float(eigen[0]),correlation_eigenvalue_max=float(eigen[-1]),
        regularized_condition=float((eigen[-1]+noise**2)/(eigen[0]+noise**2)),
        source_energy_perturbation_scale=1e-8,source_gradient_perturbation_scale=1e-6,
        maximum_control_energy_sensitivity=float(sensitivity[:,0].max()),
        maximum_control_gradient_sensitivity=float(sensitivity[:,1:].max()),
        direct_coefficient_solve_checks=sensitivity_checks,
        interpretation='worst-sign linear propagation at fixed mean and kernel; declared refinement scales, not a rigorous QM error bound')
    record=dict(schema='matrix.capture.fit-failure-diagnosis.v1',host=host,
        observations_sha256=sha256_file(datafile),model_sha256=sha256_file(fit_root/'selected_parent_field.json'),
        source_check=source_check,source_metadata=metadata,field_levels=levels,
        radial_support=radial_support,training_deleted_configuration_errors=dict(
            energy_rms=selection['energy_rms_hartree'],gradient_rms=selection['projected_gradient_rms_au'],score=selection['score']),
        numerical_conditioning=conditioning,new_qm_points=0,fit_procedure_changed=False,
        proposed_radial_domain_preview=preview,controls_removed=False,tolerances_changed=False)
    atomic_json_write(output,record,allow_nan=False)
    print(json.dumps({k:v for k,v in record.items() if k not in ('source_metadata','radial_support')}),flush=True)
    print(json.dumps(dict(radial_support={k:v for k,v in radial_support.items() if k!='patches'})),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','fit_root','output'):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.source,a.fit_root,a.output)
