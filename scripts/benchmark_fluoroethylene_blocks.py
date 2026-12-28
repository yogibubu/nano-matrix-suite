"""Five chemically grouped two-/three-mode contractions of all twelve modes."""
from pathlib import Path
from types import SimpleNamespace
from math import factorial
import argparse
import hashlib
import inspect
import json
import time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.special import eval_hermite
from full_metric_benchmark_common import require_compute_host,lobatto,product_configurations,sampled_product_rule
from fluoroethylene_field import ResidentFluoroethyleneField
from rovib_multimode_blocks import PermutedCoordinateField,contracted_blocks
from rovib_polynomial_control import native_polynomials
from rovib_block_polynomial_control import OrderedPolynomial,BlockPolynomialControl
from matrix_pdvci import product_states
from matrix_trinity import ContractedProductRule,FullMetricWeakForm
from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid
from balanced_rovib_candidates import translated_correlation_space
from rovib_block_kinetic_control import BlockKineticPolynomialControl
from rovib_kinetic_polynomial_control import CoefficientPolynomial
from fluoroethylene_metric_control import metric_control


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--chart',choices=['rectilinear','curvilinear'],default='curvilinear')
    p.add_argument('--grid',type=int,default=20);p.add_argument('--width',type=float,default=4.)
    p.add_argument('--levels',type=int,default=32);p.add_argument('--bath-total',type=int,default=6)
    p.add_argument('--cutoff',type=float,default=3500);p.add_argument('--power',type=int,default=16)
    p.add_argument('--seed',type=int,default=701)
    p.add_argument('--bath-kind',choices=['ordinal','normal'],default='ordinal')
    p.add_argument('--balanced-correlation',type=int,default=0,help='translated common bath for ground, low fundamentals and 2nu9')
    p.add_argument('--control',choices=['native','kinetic-linear'],default='native')
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve();a.output.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    label='curvilinear_fit_derivative_only';path=root/f'field_{label}.npz';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    validation=json.loads((root/'field_validation.json').read_text())['fields'][label]
    if not validation['passed'] or validation['field_sha256']!=digest:raise ValueError('qualified identical field required')
    source=ResidentFluoroethyleneField(root,label,a.chart)
    qualification=json.loads((root/'geometry_qualification.json').read_text())
    if not qualification['passed'] or qualification['geometry_source_sha256']!=hashlib.sha256(Path(inspect.getfile(type(source.geometry))).read_bytes()).hexdigest():
        raise ValueError('current coordinate implementation must be qualified')
    groups=((0,3),(1,2,4),(5,6,7),(8,9),(10,11));order=np.array(sum(groups,()),int);sizes=tuple(map(len,groups))
    field=PermutedCoordinateField(source,order);chars=np.array(source.record['mode_reflection_characters'])[order]
    signature=hashlib.sha256(path.read_bytes()+(root/'reference.json').read_bytes()).hexdigest()
    owners=(contracted_blocks,BlockPolynomialControl,FullMetricWeakForm,type(source.geometry),cartesian_internal_rotation_metric_grid,translated_correlation_space)
    if a.control=='kinetic-linear':owners+=(BlockKineticPolynomialControl,CoefficientPolynomial,metric_control)
    implementations={Path(inspect.getfile(owner)).name:hashlib.sha256(Path(inspect.getfile(owner)).read_bytes()).hexdigest() for owner in owners}
    implementations[Path(__file__).name]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    name=f'CH2CHF_blocks_{a.chart}_E{a.cutoff:g}_b{a.bath_total}_p{a.power}_s{a.seed}_w{a.width:g}_g{a.grid}_l{a.levels}'
    if a.bath_kind=='normal':name+='_normal'
    if a.balanced_correlation:name+=f'_bal{a.balanced_correlation}'
    if a.control!='native':name+='_'+a.control
    rawpath=a.output/(name+'_raw.npz');meta_path=rawpath.with_suffix('.json')
    if rawpath.exists():
        saved=np.load(rawpath);meta=json.loads(meta_path.read_text())
        if str(saved['field_sha256'])!=signature or meta['implementation_sha256']!=implementations:raise ValueError('block checkpoint differs; preserve before replacement')
        raw={key:saved[key] for key in ('hamiltonian_cm','overlap','coriolis_cm','rotational_cm','dipole_debye')}
        rows=saved['configurations'];normal_parents=saved['normal_parents'];print('RESUME',name,flush=True)
    else:
        axes=[lobatto(a.grid,(-a.width,a.width)) for _ in range(12)]
        cut_identity=signature+json.dumps(dict(chart=a.chart,order=order.tolist(),
            geometry_source=implementations[Path(inspect.getfile(type(source.geometry))).name],
            metric_source=implementations[Path(inspect.getfile(cartesian_internal_rotation_metric_grid)).name]),sort_keys=True)
        blocks,reference,reference_matrix,energies,details=contracted_blocks(axes,sizes,field,a.levels,chars,
            cache_directory=root/'correlated_block_cache'/a.chart,source_signature=cut_identity)
        parents=[];parent_weights=[];offset=0
        for b,block in enumerate(blocks):
            dimension=sizes[b];candidates=product_configurations([9]*dimension,8)
            weights=np.prod(np.column_stack([np.interp(block.coordinates[:,i],axes[offset+i][0],axes[offset+i][1]) for i in range(dimension)]),axis=1)
            functions=np.ones((len(block.values),len(candidates)))
            for i in range(dimension):
                q=block.coordinates[:,i,None];levels=candidates[:,i]
                functions*=eval_hermite(levels[None,:],q)*np.exp(-q*q/2)/(np.pi**.25*np.sqrt(np.array([2**int(k)*factorial(int(k)) for k in levels]))[None,:])
            functions*=np.sqrt(weights[:,None]);functions/=np.linalg.norm(functions,axis=0)[None,:]
            overlap=functions.T@block.values;ii,jj=linear_sum_assignment(-abs(overlap.T)**2)
            assignment=jj[np.argsort(ii)];parents.append(candidates[assignment]);parent_weights.append(abs(overlap[assignment,np.arange(a.levels)])**2)
            offset+=dimension
        modal=tuple(SimpleNamespace(active_size=len(e),virtual_size=len(e),energies_cm=e) for e in energies)
        window=product_states(modal,use_virtual_space=True,energy_cutoff_cm=a.cutoff)
        if not 0<=a.bath_total<=10:raise ValueError('declared block-ordinal bath must be 0 through 10')
        if a.bath_kind=='normal':
            weights=[np.sum(parent,axis=1) for parent in parents]
            if any(weight[0]!=0 or np.count_nonzero(weight==0)!=1 for weight in weights):
                raise ValueError('unique harmonic-ground assignment required for weighted bath')
            bath=[]
            def visit(prefix,remaining):
                b=len(prefix)
                if b==len(blocks):bath.append(tuple(prefix));return
                for level,weight in enumerate(weights[b]):
                    if weight<=remaining:visit(prefix+[level],remaining-int(weight))
            visit([],a.bath_total)
        else:bath=product_configurations([a.levels]*len(blocks),a.bath_total)
        combined=set(window)|set(map(tuple,bath))
        targets=[]
        if a.balanced_correlation:
            if a.bath_kind!='normal' or not 1<=a.balanced_correlation<=4:
                raise ValueError('balanced correlation requires a normal-parent bath and degree 1 through 4')
            targets=[np.zeros(12,int)]+[np.eye(12,dtype=int)[i] for i in range(5)]+[2*np.eye(12,dtype=int)[0]]
            combined|=translated_correlation_space(parents,groups,targets,a.balanced_correlation,maximum_states=8000)
        rows=np.array(sorted(combined,key=lambda row:(sum(energies[b][row[b]]-energies[b][0] for b in range(len(blocks))),row)),int)
        if len(rows)>8000:raise MemoryError('explicit correlated candidate ceiling exceeded')
        v,d=native_polynomials(root,source,label);v=OrderedPolynomial(v,order);d=OrderedPolynomial(d,order)
        print('ASSEMBLE CONTROL',name,a.control,'products',len(rows),flush=True)
        if a.control=='kinetic-linear':
            metric,ell0,ell1=metric_control(root,source)
            ordered=CoefficientPolynomial({tuple(powers[order]):coefficient[np.ix_(order,order)]
                for powers,coefficient in zip(metric.powers,metric.coefficients)})
            control=BlockKineticPolynomialControl(field,blocks,rows,v,d,ordered,ell0[order],ell1[np.ix_(order,order)])
        else:control=BlockPolynomialControl(field,blocks,rows,reference,reference_matrix,v,d)
        normal_parents=np.zeros((len(rows),12),int)
        for b,group in enumerate(groups):normal_parents[:,group]=parents[b][rows[:,b]]
        ids,prob=sampled_product_rule(blocks,rows,a.power,a.seed)
        rule=ContractedProductRule(blocks,rows,control,coordinate_id=field.coordinate_id,indices=ids,probabilities=prob,
            batch_size=256,maximum_workspace_bytes=32*1024**3)
        producer=FullMetricWeakForm(rule,reference_hamiltonian=control.hamiltonian,reference_field=control.reference_field)
        print('START',name,'products',len(rows),'samples',len(ids),flush=True)
        raw=producer.project();raw['dipole_debye']+=control.matrix
        block_chars=[np.array(detail['characters']) for detail in details]
        labels=np.prod(np.column_stack([block_chars[b][rows[:,b]] for b in range(len(blocks))]),axis=1)
        pair=labels[:,None]*labels[None,:];polar=np.array([1,1,-1]);axial=-polar;removed={}
        def clean(value,character,key):
            allowed=pair==character;removed[key]=float(np.max(abs(value[~allowed]),initial=0));return value*allowed
        raw['hamiltonian_cm']=clean(raw['hamiltonian_cm'],1,'H')
        raw['coriolis_cm']=np.array([clean(raw['coriolis_cm'][i],axial[i],f'C{i}') for i in range(3)])
        raw['rotational_cm']=np.array([[clean(raw['rotational_cm'][i,j],axial[i]*axial[j],f'R{i}{j}') for j in range(3)] for i in range(3)])
        raw['dipole_debye']=np.array([clean(raw['dipole_debye'][i],polar[i],f'D{i}') for i in range(3)])
        meta=dict(host=host,molecule='CH2=CHF',vibrational_modes=12,field_sha256=signature,field_label=label,
            chart=a.chart,groups=groups,mode_order=order.tolist(),grid=a.grid,width=a.width,levels=a.levels,control=a.control,
            bath_total=a.bath_total,bath_kind=a.bath_kind,cutoff_cm=a.cutoff,power=a.power,seed=a.seed,products=len(rows),samples=len(ids),
            balanced_correlation_degree=a.balanced_correlation,balanced_targets=[t.tolist() for t in targets],
            primitive_tensor_nodes=a.grid**12,block_details=details,block_reflection_characters=[c.tolist() for c in block_chars],
            block_harmonic_parents=[p.tolist() for p in parents],block_parent_weights=[p.tolist() for p in parent_weights],
            axial_characters=[axial.tolist()],polar_characters=[polar.tolist()],symmetry_projection_removed=removed,
            implementation_sha256=implementations,seconds=time.monotonic()-start,electronic_evaluations=0,
            scope='correlated-block nuclear basis on the same qualified resident molecular model; basis/grid/domain/quadrature convergence required')
        np.savez_compressed(rawpath,**raw,configurations=rows,normal_parents=normal_parents,field_sha256=signature)
        meta_path.write_text(json.dumps(meta,indent=2)+'\n')
    e,u=eigh(raw['hamiltonian_cm'],subset_by_index=(0,min(40,len(rows))-1))
    dominant=np.argmax(abs(u)**2,axis=0)
    report=dict(provenance=meta,ground_energy_cm=float(e[0]),origins_cm=(e-e[0]).tolist(),dominant_normal_parents=normal_parents[dominant].tolist(),
        dominant_weights=np.max(abs(u)**2,axis=0).tolist(),seconds=time.monotonic()-start)
    (a.output/(name+'_summary.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('DONE',name,'origins',(e-e[0])[:12].tolist(),'seconds',report['seconds'],flush=True)


if __name__=='__main__':main()
