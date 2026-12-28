"""Conditional residual-amplitude sensitivity on frozen electronic evidence.

The two endpoints are defined using retained E/G records alone. Neither the
excluded records nor rates select them. The native field, asymptotic terms,
contact reconstruction and positive shape completion remain unchanged. This
finite profile is a model sensitivity envelope, not a confidence interval or
an estimate of electronic-structure uncertainty.
"""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket
import numpy as np


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    p.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist())+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--targets',type=Path,required=True)
    p.add_argument('--jets',type=Path,required=True)
    p.add_argument('--original-jets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--host',required=True)
    p.add_argument('--stage',choices=('prepare','capture','network'),required=True)
    p.add_argument('--member',choices=('minus','plus'))
    p.add_argument('--power',type=int,default=12)
    p.add_argument('--direction',choices=('amplitude','radial-metric','angular-metric'),default='amplitude')
    p.add_argument('--maximum-step',type=float,default=.25)
    p.add_argument('--network-reference',type=Path)
    p.add_argument('--internal',type=Path)
    p.add_argument('--network-subdirectory')
    a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():
        raise ValueError('verified remote compute host required')
    if not np.isfinite(a.maximum_step) or not 0<a.maximum_step<=.25:
        raise ValueError('finite profile step in (0,0.25] required')
    from matrix_architect.capture_batch import FrozenCaptureInteraction, BOHR_ANGSTROM, capture_descriptors
    from matrix_architect.capture_protocol import load_qualified_capture_field
    from matrix_architect.positive_completion import ForceCompatibleLowerEnvelope
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_oracle import reaction_contacts_from_request
    from matrix_kinetics import compile_oracle_smith_surfaces
    req=json.loads(a.request.read_text())
    nominal,q=load_qualified_capture_field(req['model'],req['qualification'])
    if digest(a.targets)!=q['evidence_sha256']['targets']:
        raise ValueError('profile requires the original qualified electronic evidence')
    contract=read_oracle_sonic_contract(req['coordinate_file'])
    binding=compile_oracle_smith_surfaces(contract,read_gic_definition_from_xyzin(req['coordinate_file']),
        req['masses_amu'],req['radii_angstrom'],reaction_contacts=reaction_contacts_from_request(
            contract,json.loads(Path(req['reaction_contacts']).read_text())))
    a.output.mkdir(parents=True,exist_ok=True)
    data=np.load(a.targets)
    x=data['xyz_angstrom'];held=data['validation_indices'];train=np.setdiff1d(np.arange(len(x)),held)
    if digest(a.jets)!=q['evidence_sha256']['jets']:
        raise ValueError('reuse the original qualified force directions')
    stored=np.load(a.jets)
    if not np.array_equal(stored['excluded_indices'],held):
        raise ValueError('changed force-observation exclusions')
    frames=stored['physical_frames']
    if digest(a.original_jets)!=q['evidence_sha256']['original_jets']:
        raise ValueError('reuse the original acquisition metric')
    original=np.load(a.original_jets);oldn=len(original['observations'])
    maps=np.stack([u@np.linalg.pinv(v,rcond=1e-10) for u,v in
        zip(original['derivatives'],stored['derivatives'][:oldn])])
    if (abs(np.einsum('nij,njp->nip',maps,stored['derivatives'][:oldn])-original['derivatives']).max()>1e-8
            or abs(np.einsum('nij,nj->ni',maps,stored['observations'][:oldn,1:])-original['observations'][:,1:]).max()>1e-8):
        raise ValueError('original force metric is not recoverable')
    target=stored['observations'].copy();target[:oldn]=original['observations']
    def observations(field):
        derivatives=[]
        for frame in frames.transpose(1,0,2):
            v=frame.reshape(x.shape)*BOHR_ANGSTROM
            def fd(h):
                try:
                    return (field(x+h*v)-field(x-h*v))/(2*h)
                except ValueError as error:
                    if 'below its acquired radial interval' not in str(error):
                        raise
                # Boundary observations have only an inward-supported side.
                # Use a fourth-order one-sided derivative without extending
                # or clipping the acquired potential interval.
                values=[]
                for xi,vi in zip(x,v):
                    try:
                        value=(field((xi+h*vi)[None])-field((xi-h*vi)[None]))[0]/(2*h)
                    except ValueError as error:
                        if 'below its acquired radial interval' not in str(error): raise
                        for sign in (1,-1):
                            try:
                                energies=field(np.array([xi+sign*k*h*vi for k in range(5)]))
                                value=sign*np.dot([-25,48,-36,16,-3],energies)/(12*h)
                                break
                            except ValueError as error:
                                if 'below its acquired radial interval' not in str(error): raise
                        else: raise ValueError('no supported derivative side')
                    values.append(value)
                return np.array(values)
            coarse,fine=fd(2e-5),fd(1e-5)
            if np.max(abs(coarse-fine))>1e-6:
                raise ValueError('unresolved directional force check')
            derivatives.append((4*fine-coarse)/3)
        result=np.column_stack([field(x),*derivatives])
        result[:oldn,1:]=np.einsum('nij,nj->ni',maps,result[:oldn,1:])
        return result
    def record(scale):
        r=copy.deepcopy(nominal.record)
        if a.direction=='amplitude':
            r['residual']['observations']=(np.asarray(r['residual']['observations'])*scale).tolist()
        else:
            length=np.asarray(r['residual']['length'],float)
            # capture_descriptors defines five angular invariants followed
            # by softened pair distances. A shared scaling respects every
            # stored permutation within each descriptor family.
            indices=slice(5,None) if a.direction=='radial-metric' else slice(None,5)
            length[...,indices]*=scale
            r['residual']['length']=length.tolist()
        return r
    def bound_stats(error, indices):
        return dict(energy_max_hartree=float(abs(error[indices,0]).max()),
                    derivative_max_hartree_per_bohr=float(abs(error[indices,1:]).max()))
    if a.stage=='prepare':
        if (a.output/'profile.json').exists():
            raise FileExistsError('preserve the completed profile')
        center=observations(nominal)
        slope=(observations(FrozenCaptureInteraction(record(1.001)))-center)/.001
        # A fixed 5% of each original E/G tolerance is the allowed retained
        # displacement. The same absolute rule applies to every configuration.
        budget=5e-6
        step=min(a.maximum_step,budget/max(float(abs(slope[train]).max()),np.finfo(float).tiny))
        for _ in range(20):
            fields={name:FrozenCaptureInteraction(record(1+sign*step))
                    for name,sign in [('minus',-1),('plus',1)]}
            predictions={name:observations(field) for name,field in fields.items()}
            if max(float(abs(v[train]-center[train]).max()) for v in predictions.values())<=budget*(1+1e-8):
                break
            step*=.9
        else: raise ValueError('retained-only finite profile unresolved')
        report=dict(schema='matrix.vrc.retained_residual_profile.v1',host=socket.getfqdn(),
            nominal_potential_id=nominal.potential_id,coordinate_id=binding.coordinate_id,
            source_sha256={k:digest(req[k]) for k in ('model','qualification','coordinate_file','reaction_contacts')},
            targets_sha256=digest(a.targets),excluded_indices=held.tolist(),
            force_jets_sha256=digest(a.jets),
            original_force_jets_sha256=digest(a.original_jets),
            retained_perturbation_budget=budget,relative_amplitude_step=step,
            direction=a.direction,maximum_step=a.maximum_step,
            selection='retained E/G only; symmetric residual parameter profile',
            scope='conditional parameter sensitivity; not statistical coverage or electronic uncertainty',
            excluded_used_for_selection=False,new_electronic_jobs=0,members={})
        prior=ForceCompatibleLowerEnvelope.from_dict(nominal.record['shape_reference'])
        for name,field in fields.items():
            folder=a.output/name;folder.mkdir(exist_ok=False)
            save(folder/'model.json',field.record)
            err=predictions[name]-target
            train_stats=bound_stats(err,train);held_stats=bound_stats(err,held)
            checker=binding.engine(lambda xyz:field(xyz)-(prior.values(capture_descriptors(xyz,field.record)[0])-prior.floor),
                potential_id=field.potential_id,rotationally_invariant=True,batch_size=1024)
            support=checker.check_surface_support(binding.surfaces,minimum_energy_hartree=prior.floor+1e-4,
                energy_tolerance_hartree=1e-4,seed=804719,power=11)
            passed=all(v<=1e-4 for row in (train_stats,held_stats) for v in row.values()) and support['surface_support_pass']
            entry=dict(potential_id=field.potential_id,training=train_stats,excluded=held_stats,
                surface_support=support,finite_profile_checks_pass=bool(passed),
                production_field_promoted=False,model_sha256=digest(folder/'model.json'))
            save(folder/'checks.json',entry);report['members'][name]=entry
        report['all_members_pass']=all(v['finite_profile_checks_pass'] for v in report['members'].values())
        save(a.output/'profile.json',report)
        print(json.dumps({k:report[k] for k in ('relative_amplitude_step','all_members_pass')}),flush=True)
        return
    profile=json.loads((a.output/'profile.json').read_text())
    if (not profile['all_members_pass'] or profile['nominal_potential_id']!=nominal.potential_id
            or profile['targets_sha256']!=digest(a.targets)
            or profile.get('direction','amplitude')!=a.direction):
        raise ValueError('failed or changed profile evidence')
    folder=a.output/a.member
    if digest(folder/'model.json')!=profile['members'][a.member]['model_sha256']:
        raise ValueError('changed profile model')
    field=FrozenCaptureInteraction(json.loads((folder/'model.json').read_text()))
    if a.stage=='capture':
        if (folder/'capture.json').exists():
            previous=json.loads((folder/'capture.json').read_text())
            if previous['potential_id']!=field.potential_id or previous['power']!=a.power:
                raise ValueError('changed completed profile quadrature')
            return
        from matrix_kinetics.vrc_resolved import variational_resolved_flux,thermal_resolved_statistics
        engine=binding.engine(field,potential_id=field.potential_id,rotationally_invariant=True,
            batch_size=1024,workers=1,evaluator_thread_safe=True,cache_directory=folder/'energies')
        flux=variational_resolved_flux(engine,binding.surfaces,np.arange(*req['energy_grid_cm']),
            np.arange(*req['J_grid']),reference=req['energy_reference'],
            seed=393616,power=a.power,replicates=4,shell_order=3,
            include_separated_asymptote=True,angular_sampling='balanced-inertia',
            retain_contact_contributions=True,checkpoint_directory=folder/'resolved_surfaces')
        np.savez_compressed(folder/'resolved.npz',energy_cm=flux.energy_cm,j=flux.j,crp=flux.crp,
            standard_error=flux.standard_error,replicate_crp=flux.replicate_crp,
            replicate_contact_crp=flux.replicate_contact_crp)
        def stats(rep):
            return thermal_resolved_statistics(replace(flux,crp=rep.mean(0),replicate_crp=rep),
                *binding.fragments,req['temperatures_kelvin'])
        save(folder/'capture.json',dict(potential_id=field.potential_id,power=a.power,
            temperatures_K=req['temperatures_kelvin'],total=stats(flux.replicate_crp),
            channels={k:stats(v) for k,v in binding.domain_partition.aggregate(flux.replicate_contact_crp,axis=1).items()},
            provenance=flux.provenance,scope=profile['scope']))
        print('CAPTURE COMPLETE',a.member,flush=True)
    else:
        from matrix_kinetics.master_equation.capture_matching import replace_resolved_entrance
        import subprocess,sys,os
        reference=json.loads(a.network_reference.read_text())
        packet=np.load(folder/'resolved.npz');counts=np.load(a.internal)['counts']
        de=float(reference['wells'][0]['width_cm'][0])
        network=replace_resolved_entrance(reference,packet['energy_cm'],packet['j'],packet['crp'],
            np.arange(len(counts))*de,counts,provenance=dict(profile_model_id=field.potential_id,
                profile_sha256=digest(a.output/'profile.json'),capture_sha256=digest(folder/'resolved.npz'),
                conditional_profile=True))
        if a.network_subdirectory:
            if Path(a.network_subdirectory).name!=a.network_subdirectory:
                raise ValueError('network version must be a single directory component')
            folder=folder/a.network_subdirectory
            folder.mkdir(exist_ok=True)
        network['pressures_Pa']=[0.,1e5]
        network['qualification']['capture_flux']=dict(qualified=False,
            source=str(a.output/'profile.json'),reason='finite conditional profile, not a promoted production field')
        network['execution'].update(checkpoint_directory=str(folder/'network_checkpoints'))
        save(folder/'network_request.json',network)
        with (folder/'network.log').open('w') as log:
            subprocess.run([sys.executable,'-m','matrix_kinetics.bane','N',str(folder/'network_request.json'),
                str(folder/'network.json')],check=True,stdout=log,stderr=subprocess.STDOUT,env=os.environ)
        print('NETWORK COMPLETE',a.member,flush=True)


if __name__=='__main__':main()
