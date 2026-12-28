"""Read-only scalar/matrix and ridge-residual identity on construction rows."""
import argparse,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root,case,candidate,protocol):
    host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_global_radial import GlobalRadialAngularResidual,radial_angular_jets,short_range_jets
    from matrix_kinetics.capture_pes import FragmentAngularGramChart
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    if case!='ch3oh_oh':raise ValueError('this diagnostic is restricted to the positive reference')
    out=root/case;request=json.loads((out/'request.json').read_text());row=json.loads((out/(candidate+'.json')).read_text())
    cfg=json.loads(protocol.read_text());c=next(a for a in cfg['cases'] if a['id']==case)
    source=Path(c['source']);before=sha256_file(source);data=np.load(source,allow_pickle=False)
    held=data['held'];train=np.setdiff1d(np.arange(len(data['ids'])),held)
    xyz=data['xyz_angstrom'][train];frames=data['frames'][train];y=data['observations'][train]
    path=Path('/Users/vincenzobarone/CodexRuns/bane-gaussian-powers-krep-20261214')/case/'model.json'
    record=json.loads(path.read_text())['parent']['pair'];model=MappedExpPEGaussianModel.from_dict(record)
    solution=np.load(out/(candidate+'.npz'));p=solution['physical'];co=solution['coefficients']
    r=model.model.to_dict();a=p.reshape(-1,4)
    for i,k in enumerate(('epsilon_hartree','attraction4_hartree','attraction6_hartree','attraction8_hartree')):r[k]=a[:,i].tolist()
    r['alpha']=(row['b']*np.array(r['r_min_angstrom'])).tolist()
    physical=MappedExpPEGaussianModel(model.atoms,model.recipes,ExpPEGaussianModel.from_dict(r))
    fg=physical.model.fragment_ids[:len(physical.atoms)];groups=tuple(tuple(np.flatnonzero(fg==i)) for i in (0,1))
    chart=FragmentAngularGramChart(groups);q,jac=chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
    extent=sum(np.mean(np.sum((xyz[0,list(g)]-xyz[0,list(g)].mean(0))**2,axis=1)) for g in groups)
    stop=1+sum(map(len,groups));z,dz=radial_angular_jets(q,dq,extent,stop)
    jets=short_range_jets(z,dz,request['radial_maximum_angstrom'],request['transition_angstrom'])
    residual=GlobalRadialAngularResidual(jets,co,np.r_[row['lr'],np.full(q.shape[1]-1,np.sqrt(3)*row['la'])],
        tuple(map(tuple,request['permutations'])),extent,stop,request['radial_maximum_angstrom'],request['transition_angstrom'])
    field=ScanCompletedPairInteraction(PairResidualInteraction(physical,chart,residual),())
    prediction=field.predict_jets(xyz,frames)
    kernel=np.load(out/'kernel_cache'/f"kernel_r{row['lr']}_a{row['la']}.npy")
    e,g,_,_=physical.evaluate_arrays(xyz)
    mean=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
    matrix_prediction=mean+(kernel@co).reshape(y.shape)
    error=y-prediction
    scale=row['fit']['covariance_scale'];alpha=co*scale/1e4
    ridge_error=(row['ridge']*alpha/1e4).reshape(y.shape)
    where=np.unravel_index(abs(error).argmax(),error.shape)
    # Independent Cartesian force differences at construction configurations.
    checked=train[:3];query=data['xyz_angstrom'][checked]
    analytic=np.array([field.cartesian_energy_gradient(x)[1] for x in query]);h=1e-5
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM
    finite=np.empty_like(analytic)
    for i in range(query.shape[1]*3):
        d=np.zeros_like(query);d.reshape(len(query),-1)[:,i]=h*BOHR_ANGSTROM
        finite.reshape(len(query),-1)[:,i]=(field(query+d)-field(query-d))/(2*h)
    report=dict(candidate=candidate,no_coefficient_solve=True,controls_evaluated=False,
        source_unchanged=sha256_file(source)==before,matrix_vs_scalar_max=float(abs(prediction-matrix_prediction).max()),
        ridge_identity_max=float(abs(error-ridge_error).max()),training_energy_max=float(abs(error[:,0]).max()),
        training_gradient_max=float(abs(error[:,1:]).max()),cartesian_fd_max=float(abs(analytic-finite).max()),
        worst_source_index=int(train[where[0]]),worst_source_id=str(data['ids'][train[where[0]]]),worst_component=int(where[1]),
        error_at_worst=float(error[where]),ridge_error_at_worst=float(ridge_error[where]))
    atomic_json_write(out/'training_diagnostic.json',report,allow_nan=False)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('case');p.add_argument('candidate');p.add_argument('protocol',type=Path)
    a=p.parse_args();run(a.root,a.case,a.candidate,a.protocol)
