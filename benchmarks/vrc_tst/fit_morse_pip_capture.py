"""Fit physical pair fields plus symmetry-adapted Morse polynomial couplings.

Uses only saved E/G blocks. Basis construction is geometric, all nonlinear
choices use complete training-block deletion conditional on physical means
fitted to the training set. Independent controls assess the selected model once. No new electronic points are requested or calculated.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def fit(case_path,root,*,complete=True):
    from scipy.linalg import svd
    from matrix_core import atomic_json_write,sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart
    from matrix_kinetics.morse_pip import MorsePIPResidual,connected_morse_orbits,complete_morse_orbits
    from math import comb

    host_identity();case=json.loads(case_path.read_text())
    construction=json.loads((root/'construction.json').read_text())
    observations=root/'fit_root_followed/endpoints.npz'
    data=np.load(observations);xyz,frames=data['xyz'],data['frames']
    held=data['held'];train=np.setdiff1d(np.arange(len(xyz)),held)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    groups=[np.array(g)-1 for g in construction['fragment_atoms']]
    oracle=read_oracle_sonic_contract(root/'complex.xyzin')
    smith=read_gic_definition_from_xyzin(root/'complex.xyzin')
    _,_,pairs,permutations=automatic_pair_seed(construction['atoms'],
        np.array(smith.reference_coordinates_angstrom),groups,oracle.primary_topology,
        construction['electronic_pivot_seeds'],[f['charge'] for f in case['fragments']])
    chart=PairDistanceChart(pairs);q,jac=chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
    minimum=q[train].min(0)
    shifts=np.min(np.array([minimum[list(p)] for p in permutations]),axis=0)
    variants=('compact','grouped','double-exponential')
    paths={v:root/'fit_root_followed'/v/'physical_field.json' for v in variants}
    models={v:MappedExpPEGaussianModel.from_dict(json.loads(p.read_text())) for v,p in paths.items()}
    means={}
    for v,model in models.items():
        e,g,_,_=model.evaluate_arrays(xyz)
        means[v]=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
    targets=np.column_stack([(y-means[v])[train].ravel() for v in variants])
    nblock=y.shape[1];nrows=len(train)*nblock
    out=root/('morse_pip_complete' if complete else 'morse_pip');out.mkdir(exist_ok=True)
    basis_builder=complete_morse_orbits if complete else connected_morse_orbits
    request=dict(observations_sha256=sha256_file(observations),
        physical_means_sha256={v:sha256_file(p) for v,p in paths.items()},
        training_ids=data['ids'][train].tolist(),control_ids=data['ids'][held].tolist(),
        lengths_angstrom=[.35,.5,.75,1.,1.5,2.],degrees=[1,2,3,4,5,6,8,10] if complete else [2,3,4,5,6,8],
        maximum_basis=min(5000,2*nrows) if complete else 3000,
        regularizations=[1.e-12,1.e-10,1.e-8,1.e-6,1.e-4,1.e-2],
        descriptor='complete symmetry-adapted Morse polynomial' if complete else 'connected Morse polynomial',
        control_targets_used_for_selection=False,new_electronic_points=0)
    saved=out/'request.json'
    if saved.exists() and json.loads(saved.read_text())!=request:
        raise ValueError('Morse polynomial search inputs changed')
    atomic_json_write(saved,request,allow_nan=False)
    winners=[]
    for degree in request['degrees']:
        if complete:
            raw=comb(len(pairs)+degree,degree)-1
            if raw>100000 or raw/len(permutations)>request['maximum_basis']:continue
        orbits=basis_builder(pairs,degree,permutations)
        if len(orbits)>request['maximum_basis']:continue
        for length in request['lengths_angstrom']:
            path=out/f'degree{degree}_length{length:g}.json'
            if path.exists():
                winners.append(json.loads(path.read_text())['best']);continue
            template=MorsePIPResidual(orbits,np.zeros(len(orbits)),length,shifts,permutations)
            design=template.design_jets(q[train],dq[train]).reshape(nrows,-1)
            norm=np.linalg.norm(design,axis=0)
            active=norm>max(float(norm.max())*1.e-13,1.e-20)
            penalty=np.array([(1+sum(o[0]))**2 for o in orbits],float)
            scale=norm[active]*penalty[active]
            matrix=design[:,active]/scale
            u,s,vt=svd(matrix,full_matrices=False,check_finite=False)
            uy=u.T@targets;history=[];best=None
            for regularization in request['regularizations']:
                shrink=s*s/(s*s+regularization)
                weights=(vt.T@(s[:,None]/(s*s+regularization)[:,None]*uy))/scale[:,None]
                residual=targets-design[:,active]@weights
                errors=np.empty((len(train),nblock,len(variants)))
                valid=True
                for i in range(len(train)):
                    block=slice(i*nblock,(i+1)*nblock);ui=u[block]
                    complement=np.eye(nblock)-(ui*shrink)@ui.T
                    try:errors[i]=np.linalg.solve(complement,residual[block])
                    except np.linalg.LinAlgError:valid=False;break
                if not valid or not np.isfinite(errors).all():continue
                for k,variant in enumerate(variants):
                    error=errors[:,:,k]
                    row=dict(degree=degree,length_angstrom=length,regularization=regularization,
                        physical_variant=variant,basis_count=len(orbits),active_basis_count=int(active.sum()),
                        effective_parameters=float(shrink.sum()),score=float(np.sqrt(np.mean(error**2))/1.e-4),
                        energy_rms_hartree=float(np.sqrt(np.mean(error[:,0]**2))),
                        projected_gradient_rms_au=float(np.sqrt(np.mean(error[:,1:]**2))))
                    history.append(row)
                    if best is None or row['score']<best['score']:
                        coefficients=np.zeros(len(orbits));coefficients[active]=weights[:,k]
                        best=dict(row,coefficients=coefficients.tolist())
            if best is None:raise ValueError('no stable Morse polynomial block-deletion fit')
            atomic_json_write(path,dict(best=best,training_selection=history),allow_nan=False)
            winners.append(best);print(json.dumps({k:v for k,v in best.items() if k!='coefficients'}),flush=True)
    selected=min(winners,key=lambda r:r['score'])
    orbits=basis_builder(pairs,selected['degree'],permutations)
    residual=MorsePIPResidual(orbits,np.array(selected['coefficients']),selected['length_angstrom'],shifts,permutations)
    field=PairResidualInteraction(models[selected['physical_variant']],chart,residual)
    atomic_json_write(out/'candidate_field.json',field.to_dict(),allow_nan=False)
    prediction=field.predict_jets(xyz,frames);error=prediction-y
    maximum_e=float(np.max(abs(error[held,0])));maximum_g=float(np.max(abs(error[held,1:])))
    report=dict(schema='matrix.vrc.morse-pip-fit-check.v1',selection={k:v for k,v in selected.items() if k!='coefficients'},
        potential_id=field.potential_id,model_sha256=sha256_file(out/'candidate_field.json'),
        request_sha256=sha256_file(saved),training_count=len(train),excluded_count=len(held),
        training_max_energy_hartree=float(np.max(abs(error[train,0]))),
        training_max_projected_gradient_au=float(np.max(abs(error[train,1:]))),
        maximum_excluded_energy_error_hartree=maximum_e,maximum_excluded_projected_gradient_error_au=maximum_g,
        electronic_fit_passed=bool(np.max(abs(error))<=1.e-4),energy_gate_hartree=1.e-4,projected_gradient_gate_au=1.e-4,
        control_targets_used_for_selection=False,new_electronic_points=0,production_capture_authorized=False,
        controls=[dict(id=str(data['ids'][i]),radius_angstrom=float(data['radii'][i]),
            energy_error_hartree=float(error[i,0]),maximum_projected_gradient_error_au=float(np.max(abs(error[i,1:])))) for i in held])
    np.savez_compressed(out/'predictions.npz',prediction=prediction,target=y,errors=error,held=held)
    atomic_json_write(out/'validation.json',report,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!='controls'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('root',type=Path)
    parser.add_argument('--connected',action='store_true')
    args=parser.parse_args();fit(args.case.resolve(),args.root.resolve(),complete=not args.connected)
