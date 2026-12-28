"""Approved native E/G neural residual comparison on the frozen 415/9 design."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(previous,output,*,refine_from=None,lbfgs_max_iter=500,coordinates='gram'):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_nn import EnergyGradientNetwork,SymmetricEnvelopedNetwork
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from compare_radial_gram_capture import run as validate
    name='h2s_oh';case_root=previous/name
    source=previous/'data'/name/'with_fixed_radial_scans'
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    train=np.setdiff1d(np.arange(len(data['xyz'])),data['held'])
    if len(train)!=415 or len(data['held'])!=9:raise ValueError('the approved 415/9 design is required')
    template_path=case_root/'selected/selected_parent_field.json'
    template=PairResidualInteraction.from_dict(json.loads(template_path.read_text()))
    cache=np.load(case_root/'native/radial_angular/training.npz')
    q,dq,target=cache['q'],cache['dq'],cache['targets'][:,0].reshape(len(train),-1)
    request=json.loads((case_root/'native/radial_angular/request.json').read_text())
    if request['training_ids']!=data['ids'][train].tolist():raise ValueError('training role/ordering mismatch')
    if request['observations_sha256']!=sha256_file(datafile):raise ValueError('frozen data changed')
    p=template.residual.symmetry_permutations
    chart=template.chart;envelope=template.residual
    original_op=envelope.envelope_operator(q,dq)
    if coordinates=='pair-distances':
        from matrix_kinetics.capture_pes import PairDistanceChart,EnvelopedHermiteResidual
        groups=template.chart.fragment_atoms;na,nb=map(len,groups)
        chart=PairDistanceChart(tuple((int(b),int(a)) for b in groups[1] for a in groups[0]))
        permutations=[]
        for image in p:
            pa=np.array(image[1:1+na])-1;pb=np.array(image[1+na:1+na+nb])-1-na
            permutations.append(tuple(int(pb[j]*na+pa[i]) for j in range(nb) for i in range(na)))
        p=tuple(permutations)
        q,jac=chart.jets(np.ascontiguousarray(data['xyz'][train]))
        dq=np.einsum('nka,nap->nkp',data['frames'][train],jac)
        dimension=q.shape[1]
        envelope=EnvelopedHermiteResidual(q[:1],np.empty((1,0,dimension)),np.zeros(1),np.ones(dimension),0.,
            template.residual.envelope_normalization,envelope_scale_angstrom=template.residual.envelope_scale_angstrom*np.sqrt(dimension),
            envelope_power=template.residual.envelope_power,reflection=(1.,)*dimension,
            envelope_indices=tuple(range(dimension)),envelope_feature_power=1,symmetry_permutations=p)
    elif coordinates!='gram':raise ValueError('unsupported neural coordinate comparison')
    units=np.ones(q.shape[1]);units[0]=request['radial_training_span']
    if coordinates=='pair-distances':units[:]=1.
    # Dimensionless radial input; this changes units only, with the same
    # linear map on directions. The physical envelope still receives raw q.
    points=np.concatenate([q[:,image]/units for image in p])
    directions=np.concatenate([dq[:,:,image]/units for image in p])
    targets=np.tile(target,(len(p),1))
    op=envelope.envelope_operator(q,dq)
    envelope_error=float(abs(op-original_op).max())
    if envelope_error>1e-11:raise ValueError('coordinate change modified the physical envelope')
    amplitudes=np.tile(op[:,0,0],len(p));derivatives=np.tile(op[:,1:,0],(len(p),1))
    labels=[str(i)+'::sym'+str(k) for k in range(len(p)) for i in data['ids'][train]]
    output.mkdir(parents=True,exist_ok=True)
    settings=dict(host=host,authorization='User approved native E/G NN residual, (32,32), seed 0, 5000 epochs',
        observations_sha256=sha256_file(datafile),parent_template_sha256=sha256_file(template_path),
        training_count=415,control_count=9,hidden=[32,32],epochs=5000,seed=0,learning_rate=.003,
        energy_scale=.005,input_units=units.tolist(),symmetry_augmented_records=len(points),
        native_group_augmentation=True,exact_group_average_at_inference=True,
        energy_tolerance=1e-4,gradient_tolerance=1e-4,new_qm_points=0,control_targets_used_for_training=False,
        nn_owner_sha256=sha256_file(__import__('matrix_kinetics.capture_nn',fromlist=['__file__']).__file__),
        driver_sha256=sha256_file(__file__))
    settings.update(coordinates=coordinates,physical_envelope_identity_max_error=envelope_error)
    if refine_from is not None:
        refine_from=Path(refine_from)
        settings.update(authorization='User approved L-BFGS continuation from the saved weights with the recorded iteration cap',
            optimizer='torch.optim.LBFGS',max_iter=int(lbfgs_max_iter),initial_nn_sha256=sha256_file(refine_from))
    manifest=output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text())!=settings:raise ValueError('frozen NN comparison changed')
    atomic_json_write(manifest,settings,allow_nan=False)
    parent=output/'nn_parent.json'
    if not parent.exists():
        if refine_from is None:
            print(json.dumps(dict(stage='native_nn_training',epochs=5000,records=len(points))),flush=True)
            net=EnergyGradientNetwork.fit(points,targets[:,0],targets[:,1:],directions,
                source_kinds=['qm_training']*len(points),source_ids=labels,
                amplitudes=amplitudes,amplitude_derivatives=derivatives,
                hidden=(32,32),energy_scale=.005,energy_tolerance=1e-4,gradient_tolerance=1e-4,
                epochs=5000,seed=0,learning_rate=.003)
        else:
            initial=PairResidualInteraction.from_dict(json.loads(refine_from.read_text()))
            if (initial.pair.to_dict()!=template.pair.to_dict()
                    or not np.array_equal(initial.residual.input_scale,units)
                    or initial.residual.symmetry_permutations!=p
                    or initial.residual.network.provenance['source_ids']!=labels
                    or initial.residual.envelope_normalization!=envelope.envelope_normalization
                    or initial.residual.envelope_power!=envelope.envelope_power
                    or initial.residual.envelope_scale_angstrom!=envelope.envelope_scale_angstrom
                    or initial.residual.envelope_feature_power!=envelope.envelope_feature_power
                    or tuple(initial.residual.envelope_indices)!=tuple(envelope.envelope_indices)
                    or initial.residual.network.energy_scale!=.005
                    or [w.shape for w,b in initial.residual.network.layers]!=[(32,q.shape[1]),(32,32),(1,32)]):
                raise ValueError('initial NN physics, coordinate units, symmetry or labels changed')
            def save(net,info):
                atomic_json_write(output/'refinement_checkpoint.json',dict(network=net.to_dict(),**info),allow_nan=False)
            print(json.dumps(dict(stage='native_nn_lbfgs',max_iter=int(lbfgs_max_iter),initial_network_id=initial.residual.network.potential_id)),flush=True)
            net=initial.residual.network.refine_lbfgs(points,targets[:,0],targets[:,1:],directions,
                amplitudes=amplitudes,amplitude_derivatives=derivatives,energy_tolerance=1e-4,
                gradient_tolerance=1e-4,max_iter=int(lbfgs_max_iter),checkpoint=save)
        residual=SymmetricEnvelopedNetwork(net,units,p,envelope.envelope_normalization,
            envelope.envelope_scale_angstrom,envelope.envelope_power,
            envelope.envelope_feature_power,tuple(envelope.envelope_indices))
        field=PairResidualInteraction(template.pair,chart,residual)
        atomic_json_write(parent,field.to_dict(),allow_nan=False)
    field=PairResidualInteraction.from_dict(json.loads(parent.read_text()))
    actual=field.predict_jets(data['xyz'][train],data['frames'][train])
    truth=np.column_stack((data['energies'][train,0],data['derivatives'][train,0]))
    error=actual-truth
    atomic_json_write(output/'training.json',dict(energy_max=float(abs(error[:,0]).max()),
        gradient_max=float(abs(error[:,1:]).max()),passed=bool(abs(error).max()<=1e-4),
        unique_qm_training_configurations=len(train),source_symmetry_images=len(p),
        selected_hyperparameters_using_controls=False),allow_nan=False)
    try:
        validate(source.parent.parent/(name+'.json'),source,case_root/'baseline/model.json',
            output/'validated',Path('/Users/vincenzobarone/CodexRuns/bane-acquired-knots-20261211/reference_regression/pair_residual_scan_monotone/validation.json'),
            selected_field=parent,include_acquired_knots=True,expected_control_count=9)
        status=dict(completed=True,passed=True)
    except RuntimeError as exc:
        status=dict(completed=True,passed=False,error=str(exc))
    atomic_json_write(output/'status.json',status,allow_nan=False)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--refine-from',type=Path)
    p.add_argument('--lbfgs-max-iter',type=int,default=500)
    p.add_argument('--coordinates',choices=('gram','pair-distances'),default='gram')
    a=p.parse_args();run(a.previous.resolve(),a.output.resolve(),refine_from=a.refine_from.resolve() if a.refine_from else None,lbfgs_max_iter=a.lbfgs_max_iter,coordinates=a.coordinates)
