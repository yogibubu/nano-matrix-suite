"""Independent derivative, state-order and saved-observation fit diagnostics.

No electronic jobs, model selection or coefficient promotion are performed.
CASSCF is a same-data diagnostic under the frozen MC-PDFT-selected metric.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def audit(root,model_path):
    host=host_identity()
    from scipy.linalg import cho_factor,cho_solve
    from scipy.spatial.transform import Rotation
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM
    source=root/'fit_root_followed/endpoints.npz';data=np.load(source)
    xyz,frames,held=data['xyz'],data['frames'],data['held']
    train=np.setdiff1d(np.arange(len(xyz)),held)
    if not model_path.exists():
        # Complete artifact serialization from finished immutable optimizer
        # checkpoints; never restart their completed numerical evaluations.
        request_path=model_path.parent/'request.json'
        request=json.loads(request_path.read_text())
        for path,digest in request['implementation_sha256'].items():
            if sha256_file(path)!=digest:raise ValueError('frozen implementation changed')
        if sha256_file(source)!=request['source_sha256']:raise ValueError('source observations changed')
        from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
        from matrix_kinetics.capture_pes import FragmentBodyChart,PairDistanceChart,EnvelopedHermiteResidual
        best_path=model_path.parent/'best.json';best=json.loads(best_path.read_text())
        c=json.loads((root/'construction.json').read_text())
        groups=tuple(tuple(a-1 for a in g) for g in c['fragment_atoms'])
        body=request['chart']=='automatic-monomer-body'
        if body:chart=FragmentBodyChart.from_reference(xyz[0],groups)
        else:chart=PairDistanceChart(tuple((a,b) for a in groups[0] for b in groups[1]))
        q,jac=chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
        indices=tuple(range(3 if body else q.shape[1]));scale=3. if body else 3*np.sqrt(q.shape[1])
        norm=float(np.median((1+np.sum(q[train][:,indices]**2,axis=1)/scale**2)**-4))
        p=np.array(best['parameters']);metric=np.array(request['metric_groups']);ng=int(metric.max())+1
        residual=EnvelopedHermiteResidual(q[train],dq[train],np.array(best['coefficients']),
            np.exp(p[:ng])[metric],float(1/(1+np.exp(-p[-1]))),norm,
            envelope_scale_angstrom=scale,reflection=(1.,)*q.shape[1],envelope_indices=indices,
            symmetry_permutations=() if body else tuple(tuple(p) for p in request['symmetry_permutations']),
            symmetry_matrices=tuple(request['orthogonal_symmetries']))
        physical=root/'fit_root_followed'/best['physical_variant']/'physical_field.json'
        if sha256_file(physical)!=request['physical_sha256'][best['physical_variant']]:
            raise ValueError('physical mean changed')
        pair=MappedExpPEGaussianModel.from_dict(json.loads(physical.read_text()))
        record=PairResidualInteraction(pair,chart,residual).to_dict()
        record=json.loads(json.dumps(record,default=lambda v:v.item() if isinstance(v,np.generic) else v))
        atomic_json_write(model_path,record,allow_nan=False)
        atomic_json_write(model_path.parent/'checkpoint_finalization.json',dict(
            request_sha256=sha256_file(request_path),best_sha256=sha256_file(best_path),
            model_sha256=sha256_file(model_path),optimizer_evaluations_repeated=0),allow_nan=False)
    field=PairResidualInteraction.from_dict(json.loads(model_path.read_text()))
    fit_record=json.loads((model_path.parent/'best.json').read_text())
    q,jac=field.chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
    e,g,_,_=field.pair.evaluate_arrays(xyz)
    mean=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
    covariance=field.residual.covariance(q[train],dq[train]);covariance=(covariance+covariance.T)/2
    scale=np.sqrt(np.maximum(np.diag(covariance),1.e-30));noise=np.exp(fit_record['parameters'][-2])
    factor=cho_factor(covariance/scale[:,None]/scale[None,:]+(noise**2+1.e-12)*np.eye(len(scale)),lower=True)
    precision=cho_solve(factor,np.eye(len(scale)));block=mean.shape[1]
    rows=[]
    cross=field.residual.covariance(q,dq)
    for column,name in enumerate(('MC-PDFT','CASSCF')):
        target=np.column_stack((data['energies'][:,column],data['derivatives'][:,column]))
        alpha=cho_solve(factor,(target-mean)[train].ravel()/scale)
        cv=np.stack([np.linalg.solve(precision[i*block:(i+1)*block,i*block:(i+1)*block],
            alpha[i*block:(i+1)*block])*scale[i*block:(i+1)*block] for i in range(len(train))])
        error=mean+(cross@(alpha/scale)).reshape(mean.shape)-target
        rows.append(dict(electronic_endpoint=name,training_deletion_rms_au=float(np.sqrt(np.mean(cv**2))),
            control_max_energy_hartree=float(abs(error[held,0]).max()),
            control_max_projected_gradient_au=float(abs(error[held,1:]).max()),
            conditional_on_mc_pdft_selected_metric=True))
    # Deterministic off-design Cartesian directions, unrelated to fit frames.
    rng=np.random.default_rng(4137);maximum_force_error=0.;maximum_covariance_error=0.
    net_force=0.;torque=0.;samples=[]
    for index in np.linspace(0,len(xyz)-1,7,dtype=int):
        x=xyz[index];energy,gradient=field.cartesian_energy_gradient(x)
        direction=rng.normal(size=x.shape);direction/=np.linalg.norm(direction)
        step=1.e-5
        fd=(field((x+step*direction)[None])[0]-field((x-step*direction)[None])[0])*BOHR_ANGSTROM/(2*step)
        force_error=abs(float(fd-np.sum(gradient*direction)))
        rotation=Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
        ee,gg=field.cartesian_energy_gradient(x@rotation+[.3,-1.7,2.1])
        covariance_error=max(abs(ee-energy),float(abs(gg-gradient@rotation).max()))
        maximum_force_error=max(maximum_force_error,force_error)
        maximum_covariance_error=max(maximum_covariance_error,covariance_error)
        net_force=max(net_force,float(abs(gradient.sum(0)).max()))
        torque=max(torque,float(abs(np.cross(x,gradient).sum(0)).max()))
        samples.append(dict(id=str(data['ids'][index]),force_error_au=force_error,
                            rigid_covariance_error_au=covariance_error))
    reorder=[]
    for identifier in data['ids']:
        replay=root/'root_followed'/str(identifier)/'result.json'
        if not replay.exists():continue
        packet=json.loads(replay.read_text())
        original=Path(packet.get('replay_job',{}).get('source_result',
            str(root/'electronic/results'/str(identifier)/'result.json')))
        if not original.exists():continue
        a=json.loads(original.read_text());a=a.get('result',a)
        b=packet.get('result',packet)
        de_cas=b['energy_casscf_hartree']-a['energy_casscf_hartree']
        de_pdft=b['energy_pdft_hartree']-a['energy_pdft_hartree']
        if de_cas < -1.e-5 and de_pdft > 1.e-5:
            reorder.append(dict(id=str(identifier),delta_casscf_hartree=de_cas,delta_mc_pdft_hartree=de_pdft,
                original_sha256=sha256_file(original),replayed_sha256=sha256_file(replay)))
    report=dict(schema='matrix.vrc.common-capture-independent-audit.v1',host=host,
        source_sha256=sha256_file(source),model_sha256=sha256_file(model_path),potential_id=field.potential_id,
        training_count=len(train),excluded_count=len(held),same_metric_endpoint_diagnostics=rows,
        maximum_cartesian_derivative_error_au=maximum_force_error,
        maximum_rigid_covariance_error_au=maximum_covariance_error,
        maximum_net_force_au=net_force,maximum_torque_hartree_angstrom_per_bohr=torque,
        differential_checks_pass=bool(maximum_force_error<1.e-8 and maximum_covariance_error<1.e-9),
        opposite_endpoint_state_orderings=reorder,cartesian_checks=samples,
        new_electronic_points=0,production_capture_authorized=False)
    atomic_json_write(model_path.parent/'independent_audit.json',report,allow_nan=False)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('model',type=Path)
    args=parser.parse_args();audit(args.root.resolve(),args.model.resolve())
