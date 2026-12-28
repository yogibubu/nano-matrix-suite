"""Full nonpolynomial contraction after a deterministic global reference solve.

The quadratic-metric reference generates a variational nuclear basis only.
The final projected operators use the actual full metric/PES/DMS. Retained
reference eigenstates, candidate space, domain and quadrature each require
independent convergence. No electronic points are acquired.
"""
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import time
import numpy as np
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host,lobatto,sampled_product_rule
from fluoroethylene_field import ResidentFluoroethyleneField
from fluoroethylene_metric_control import metric_control
from rovib_multimode_blocks import PermutedCoordinateField,contracted_blocks
from rovib_polynomial_control import native_polynomials
from rovib_block_polynomial_control import OrderedPolynomial
from rovib_block_kinetic_control import BlockKineticPolynomialControl
from rovib_kinetic_polynomial_control import CoefficientPolynomial
from matrix_trinity import FullMetricWeakForm
from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid
from matrix_dvr.eckart_jet import local_eckart_rotation_torch
from matrix_trinity.reference_consistent_composite import pullback_potential_jet
from rovib_block_sampling import sample_block_marginals
from rovib_batched_transform import BatchedContractedProductRule
from fluoroethylene_property_control import property_controls
from rovib_projected_property_control import projected_metric_properties,controlled_properties
from rovib_parallel_reference import ParallelBlockKineticPolynomialControl
from rovib_sparse_transform import SparseTransformedProductRule
from rovib_native_kinetic_field import NativePolynomialKineticField
from rovib_fused_projection import fused_projection


def reference_eigenstates(cache,hamiltonian,characters,retain):
    import fcntl
    path=cache/f'eigenstates_{retain}.npz'
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            data=np.load(path);print('RESUME GLOBAL EIGENSTATES',retain,flush=True)
            return data['energies'],data['coefficients'],data['characters']
        values=[];vectors=[];labels=[];n=len(characters)
        for char in (1,-1):
            ids=np.flatnonzero(characters==char);count=min(retain,len(ids))
            ee,uu=eigh(hamiltonian[np.ix_(ids,ids)],subset_by_index=(0,count-1))
            full=np.zeros((n,count));full[ids]=uu;values.extend(ee);vectors.extend(full.T);labels.extend([char]*count)
        indices=np.argsort(values)[:retain];e=np.array(values)[indices];u=np.array(vectors)[indices].T;c=np.array(labels)[indices]
        np.savez_compressed(path,energies=e,coefficients=u,characters=c)
        return e,u,c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--source-raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--retain',type=int,default=96)
    p.add_argument('--power',type=int,default=18);p.add_argument('--seed',type=int,default=701)
    p.add_argument('--proposal',choices=['joint','marginal-rosenblatt'],default='marginal-rosenblatt')
    p.add_argument('--antithetic',action='store_true')
    p.add_argument('--property-control',action='store_true')
    p.add_argument('--proposal-states',type=int,default=0,help='fixed low-reference-state trace for quadrature; zero uses all retained states')
    p.add_argument('--reference-workers',type=int,default=1)
    p.add_argument('--workspace-gb',type=int,default=32)
    p.add_argument('--sparse-transform',action='store_true')
    p.add_argument('--native-kinetic-only',action='store_true')
    p.add_argument('--fused-projection',action='store_true')
    a=p.parse_args();host=require_compute_host();start=time.monotonic();root=a.campaign.resolve();a.output.mkdir(parents=True,exist_ok=True)
    if a.fused_projection and not a.property_control:raise ValueError('fused projection requires exact property controls')
    driver_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    source_raw=np.load(a.source_raw);meta=json.loads(a.source_raw.with_suffix('.json').read_text())
    rows=source_raw['configurations'];parents=source_raw['normal_parents'];n=len(rows)
    if not 1<a.retain<=n:raise ValueError('bounded retained reference space required')
    source=ResidentFluoroethyleneField(root,meta['field_label'],meta['chart'])
    field_path=root/f"field_{meta['field_label']}.npz"
    signature=hashlib.sha256(field_path.read_bytes()+(root/'reference.json').read_bytes()).hexdigest()
    if signature!=str(source_raw['field_sha256']):raise ValueError('source candidate field differs')
    qualified=json.loads((root/'field_validation.json').read_text())['fields'][meta['field_label']]
    if not qualified['passed'] or qualified['field_sha256']!=hashlib.sha256(field_path.read_bytes()).hexdigest():raise ValueError('qualified primary field required')
    order=np.array(meta['mode_order'],int);field=PermutedCoordinateField(source,order)
    owners=(type(source.geometry),cartesian_internal_rotation_metric_grid,contracted_blocks,BlockKineticPolynomialControl,
        CoefficientPolynomial,native_polynomials,OrderedPolynomial,metric_control,FullMetricWeakForm,
        local_eckart_rotation_torch,pullback_potential_jet)
    reference_class=ParallelBlockKineticPolynomialControl if a.reference_workers>1 else BlockKineticPolynomialControl
    if a.reference_workers>1:owners+=(ParallelBlockKineticPolynomialControl,)
    reference_options=dict(workers=a.reference_workers) if a.reference_workers>1 else {}
    implementations={Path(inspect.getfile(owner)).name:hashlib.sha256(Path(inspect.getfile(owner)).read_bytes()).hexdigest() for owner in owners}
    runtime_implementations=dict(implementations)
    rule_class=SparseTransformedProductRule if a.sparse_transform else BatchedContractedProductRule
    for owner in (sample_block_marginals,rule_class,property_controls,projected_metric_properties,NativePolynomialKineticField):
        file=Path(inspect.getfile(owner));runtime_implementations[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    if a.fused_projection:runtime_implementations[Path(__file__).with_name('rovib_fused_projection.py').name]=hashlib.sha256(Path(__file__).with_name('rovib_fused_projection.py').read_bytes()).hexdigest()
    qualification=json.loads((root/'geometry_qualification.json').read_text())
    if not qualification['passed'] or qualification['geometry_source_sha256']!=implementations[Path(inspect.getfile(type(source.geometry))).name]:raise ValueError('current geometry qualification required')
    axes=[lobatto(meta['grid'],(-meta['width'],meta['width'])) for _ in range(12)]
    # Reuse the exact saved node coordinates across BLAS/SciPy platforms.
    # The completed modal values and derivatives remain in their cache.
    stored_axes=[np.asarray(x) for block in meta['block_details'] for x in block['identity']['axes']]
    if len(stored_axes)!=12 or any(np.max(abs(x-axis[0]))>1e-12 for x,axis in zip(stored_axes,axes)):
        raise ValueError('saved block nodes differ from the declared Lobatto box')
    axes=[(x,axis[1],axis[2]) for x,axis in zip(stored_axes,axes)]
    identity=signature+json.dumps(dict(chart=meta['chart'],order=order.tolist(),
        geometry_source=implementations[Path(inspect.getfile(type(source.geometry))).name],
        metric_source=implementations[Path(inspect.getfile(cartesian_internal_rotation_metric_grid)).name]),sort_keys=True)
    blocks,_,_,_,details=contracted_blocks(axes,tuple(map(len,meta['groups'])),field,meta['levels'],
        np.array(source.record['mode_reflection_characters'])[order],
        cache_directory=root/'correlated_block_cache'/meta['chart'],source_signature=identity)
    digest=hashlib.sha256(signature.encode()+meta['chart'].encode()+rows.tobytes()+json.dumps(implementations,sort_keys=True).encode())
    for block in blocks:digest.update(block.values.tobytes());digest.update(block.derivatives.tobytes())
    key=digest.hexdigest();cache=root/'global_reference_cache'/key[:16];cache.mkdir(parents=True,exist_ok=True)
    v,d=native_polynomials(root,source,meta['field_label']);v=OrderedPolynomial(v,order);d=OrderedPolynomial(d,order)
    metric,ell0,ell1=metric_control(root,source)
    metric=CoefficientPolynomial({tuple(p[order]):c[np.ix_(order,order)] for p,c in zip(metric.powers,metric.coefficients)})
    hp=cache/'H.npy';dp=cache/'D.npy';receipt=cache/'reference.json'
    if receipt.exists():
        if json.loads(receipt.read_text())['reference_sha256']!=key:raise ValueError('reference cache differs')
        control=reference_class(field,blocks,rows,v,d,metric,ell0[order],ell1[np.ix_(order,order)],
            exact_matrices=(np.load(hp,mmap_mode='r'),np.load(dp,mmap_mode='r')),**reference_options)
        print('RESUME EXACT GLOBAL REFERENCE',n,flush=True)
    else:
        print('ASSEMBLE EXACT GLOBAL REFERENCE',n,flush=True)
        control=reference_class(field,blocks,rows,v,d,metric,ell0[order],ell1[np.ix_(order,order)],**reference_options)
        np.save(hp,control.hamiltonian);np.save(dp,control.matrix)
        receipt.write_text(json.dumps(dict(reference_sha256=key,implementation_sha256=implementations,products=n),indent=2)+'\n')
    chars=np.prod(np.column_stack([np.array(b['characters'])[rows[:,i]] for i,b in enumerate(details)]),axis=1)
    e,u,state_chars=reference_eigenstates(cache,control.hamiltonian,chars,a.retain)
    name=f"{a.source_raw.stem.removesuffix('_raw')}_contracted_v{a.retain}_p{a.power}_s{a.seed}"
    if a.proposal=='marginal-rosenblatt':name+='_mr'
    if a.antithetic:name+='_anti'
    if a.property_control:name+='_pc'
    if a.proposal_states:name+=f'_ps{a.proposal_states}'
    if a.sparse_transform:name+='_sparse'
    if a.native_kinetic_only:name+='_nativekin'
    if a.fused_projection:name+='_fused'
    path=a.output/(name+'_raw.npz')
    if path.exists():
        report_path=a.output/(name+'_summary.json')
        if not path.with_suffix('.json').exists() or not report_path.exists():raise ValueError('incomplete output preserved; inspect before recovery')
        previous=json.loads(path.with_suffix('.json').read_text())
        if previous['reference_sha256']!=key or previous['driver_sha256']!=driver_hash or previous.get('runtime_implementation_sha256')!=runtime_implementations:
            raise ValueError('completed checkpoint differs; preserve and use a new versioned output directory')
        print('RESUME COMPLETED CONTRACTION',name,flush=True);return
    if not 0<=a.proposal_states<=a.retain:raise ValueError('proposal trace must be within the retained space')
    proposal_states=a.proposal_states or a.retain
    if a.proposal=='marginal-rosenblatt':
        ids,prob=sample_block_marginals(blocks,rows,np.sum(abs(u[:,:proposal_states])**2,axis=1),a.power,a.seed,antithetic=a.antithetic)
    else:
        if a.antithetic:raise ValueError('antithetic pairing currently uses the marginal proposal')
        ids,prob=sampled_product_rule(blocks,rows,a.power,a.seed)
    callback=NativePolynomialKineticField(source,order,control) if a.native_kinetic_only else control
    rule=rule_class(blocks,rows,callback,coordinate_id=field.coordinate_id,indices=ids,probabilities=prob,
        batch_size=256,maximum_points=2**22,maximum_workspace_bytes=a.workspace_gb*1024**3)
    property_key=None
    if a.property_control:
        import fcntl
        mixed,rotation=property_controls(root,field)
        property_key=hashlib.sha256(key.encode()+u.tobytes()+mixed.coefficients.tobytes()+rotation.coefficients.tobytes()
            +Path(inspect.getfile(projected_metric_properties)).read_bytes()).hexdigest()
        property_path=cache/f'properties_{property_key[:16]}.npz'
        with property_path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if property_path.exists():
                saved=np.load(property_path)
                if str(saved['reference_sha256'])!=property_key:raise ValueError('projected property cache differs')
                reference_c=saved['coriolis_cm'];reference_r=saved['rotational_cm']
                print('RESUME EXACT PROJECTED PROPERTY CONTROLS',flush=True)
            else:
                print('PROJECT EXACT PROPERTY CONTROLS',flush=True)
                reference_c,reference_r=projected_metric_properties(mixed,rotation,blocks,rows,u)
                np.savez_compressed(property_path,coriolis_cm=reference_c,rotational_cm=reference_r,reference_sha256=property_key)
    print('CACHE RESIDENT FIELDS',len(ids),flush=True)
    producer=FullMetricWeakForm(rule,reference_hamiltonian=control.hamiltonian,reference_field=callback.reference_field)
    print('CONTRACT FULL METRIC',n,'to',a.retain,'samples',len(ids),flush=True)
    if a.fused_projection:raw=fused_projection(producer,u,mixed,rotation,reference_c,reference_r)
    else:
        raw=producer.project(transform=u,include_properties=not a.property_control)
        if a.property_control:
            raw['coriolis_cm'],raw['rotational_cm'],raw['dipole_debye']=controlled_properties(rule,u,mixed,rotation,reference_c,reference_r)
    raw['dipole_debye']+=np.einsum('iv,aij,jw->avw',u,control.matrix,u,optimize=True)
    pair=state_chars[:,None]*state_chars[None,:];polar=np.array([1,1,-1]);axial=-polar
    raw['hamiltonian_cm']*=pair==1
    raw['coriolis_cm']*=pair[None]==axial[:,None,None]
    raw['rotational_cm']*=pair[None,None]==(axial[:,None]*axial[None,:])[:,:,None,None]
    raw['dipole_debye']*=pair[None]==polar[:,None,None]
    final_e,final_u=eigh(raw['hamiltonian_cm']);normal=parents[np.argmax(abs(u@final_u)**2,axis=0)]
    np.savez_compressed(path,**raw,precontraction_coefficients=u,product_configurations=rows,product_normal_parents=parents,
        reference_energies_cm=e,reference_characters=state_chars,field_sha256=signature)
    provenance=dict(host=host,source_candidate_metadata=meta,source_raw_sha256=hashlib.sha256(a.source_raw.read_bytes()).hexdigest(),
        reference_sha256=key,reference_directory=str(cache),retained_vibrations=a.retain,power=a.power,seed=a.seed,
        proposal=a.proposal,proposal_states=proposal_states,antithetic=a.antithetic,samples=len(ids),sampler_sha256=runtime_implementations[Path(inspect.getfile(sample_block_marginals)).name],
        quadrature_rule_sha256=runtime_implementations[Path(inspect.getfile(rule_class)).name],runtime_implementation_sha256=runtime_implementations,
        property_control_sha256=property_key,property_control=a.property_control,
        sparse_transform=a.sparse_transform,native_kinetic_only=a.native_kinetic_only,
        fused_projection=a.fused_projection,
        reference_workers=a.reference_workers,workspace_gb=a.workspace_gb,
        implementation_sha256=implementations,driver_sha256=driver_hash,
        field_sha256=signature,basis_kind='correlated-block-reference-eigenstates',seconds=time.monotonic()-start,
        scope=__doc__,electronic_evaluations=0)
    path.with_suffix('.json').write_text(json.dumps(provenance,indent=2)+'\n')
    report=dict(provenance=provenance,ground_energy_cm=float(final_e[0]),origins_cm=(final_e-final_e[0]).tolist(),
        dominant_normal_parents=normal.tolist(),dominant_weights=np.max(abs(u@final_u)**2,axis=0).tolist())
    (a.output/(name+'_summary.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('DONE',name,(final_e-final_e[0])[:8].tolist(),'seconds',provenance['seconds'],flush=True)


if __name__=='__main__':main()
