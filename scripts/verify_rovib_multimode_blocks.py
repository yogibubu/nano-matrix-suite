"""Independent complete tensor versus correlated-block operator regression."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host,lobatto
from matrix_trinity import ContractedQuadratureBlock,ContractedProductRule,FullMetricWeakForm,RovibPointField
from rovib_multimode_blocks import contracted_blocks
from rovib_block_polynomial_control import BlockPolynomialControl,block_polynomial_matrix,block_h31_operator
from rovib_block_kinetic_control import BlockKineticPolynomialControl
from verify_rovib_polynomial_control import Polynomial


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();axis=lobatto(8,(-2.,2.));x,w,d=axis
    potential=Polynomial([[0,0],[2,0],[0,2],[1,1],[2,2]],[.7,1.,1.2,.08,.04])
    dipole=Polynomial([[0,0],[1,0],[0,1],[1,1]],[[.3,-.2,0],[0,0,.1],[0,0,-.02],[.02,.03,0]])
    def field(q):
        g=np.broadcast_to(np.eye(5),(len(q),5,5)).copy()
        g[:,0,0]+=.03*np.sin(q[:,1])**2;g[:,1,1]+=.02*np.sin(q[:,0])**2
        g[:,0,1]=g[:,1,0]=.01*q[:,0]*q[:,1]
        return RovibPointField(g,.04*q,potential(q),dipole(q),'synthetic:correlated-block','independent two-dimensional tensor test')
    one=ContractedQuadratureBlock(x[:,None],np.eye(len(x))[:,1:-1],d[:,None,1:-1])
    rows=np.array(list(product(range(len(x)-2),repeat=2)),int)
    direct=FullMetricWeakForm(ContractedProductRule((one,one),rows,field,coordinate_id='synthetic:correlated-block')).project()
    blocks,reference,reference_matrix,energies,details=contracted_blocks([axis,axis],(2,),field,8,[-1,-1])
    b=np.kron(one.values,one.values);transform=b.T@blocks[0].values
    projected={key:(None if value is None else np.einsum('iv,...ij,jw->...vw',transform,value,transform,optimize=True)) for key,value in direct.items()}
    block_rows=np.arange(8)[:,None]
    full_block=FullMetricWeakForm(ContractedProductRule(blocks,block_rows,field,coordinate_id='synthetic:correlated-block')).project()
    control=BlockPolynomialControl(field,blocks,block_rows,reference,reference_matrix,potential,dipole)
    controlled=FullMetricWeakForm(ContractedProductRule(blocks,block_rows,control,coordinate_id='synthetic:correlated-block'),
        reference_hamiltonian=control.hamiltonian,reference_field=control.reference_field).project()
    controlled['dipole_debye']+=control.matrix
    errors={key:float(np.max(abs(value-full_block[key]))) for key,value in projected.items()}
    control_errors={key:float(np.max(abs(value-controlled[key]))) for key,value in full_block.items()}
    dipole_error=float(np.max(abs(block_polynomial_matrix(dipole,blocks,block_rows)-full_block['dipole_debye'])))
    if max(list(errors.values())+list(control_errors.values())+[dipole_error])>1e-10:
        raise AssertionError((errors,control_errors,dipole_error))
    report=dict(host=host,passed=True,tensor_to_correlated_block_errors=errors,
        polynomial_control_errors=control_errors,exact_block_dipole_error=dipole_error,
        block_eigensystem=details,electronic_evaluations=0)
    # A second independent three-coordinate case tests spectators, cross-block
    # momentum derivatives and the H31 factor with nonzero density gradients.
    axis3=lobatto(6,(-2.,2.));x3,w3,d3=axis3
    v3=Polynomial([[0,0,0],[2,0,0],[0,2,0],[0,0,2],[1,1,0],[2,0,2]],[.7,1.,1.2,.9,.08,.04])
    mu3=Polynomial([[0,0,0],[1,1,0],[0,1,1],[1,1,1]],[[.3,-.2,0],[.1,.02,0],[.03,-.04,0],[0,0,.02]])
    rng=np.random.default_rng(512);hessian=rng.normal(size=(3,3,3,3))*.005
    hessian=.5*(hessian+hessian.swapaxes(-1,-2));hessian[:,2]=0
    def field3(q):
        g=np.broadcast_to(np.eye(6),(len(q),6,6)).copy()
        g[:,0,0]+=.03*np.sin(q[:,1])**2;g[:,2,2]+=.02*np.sin(q[:,0])**2
        g[:,0,1]=g[:,1,0]=.01*q[:,0]*q[:,1]
        mixed=.5*np.einsum('iakl,pk,pl->pia',hessian,q,q)
        g[:,:3,3:]=mixed;g[:,3:,:3]=mixed.swapaxes(1,2)
        return RovibPointField(g,.04*q,v3(q),mu3(q),'synthetic:three-coordinate-blocks','nonpolynomial spectator/derivative test')
    one3=ContractedQuadratureBlock(x3[:,None],np.eye(len(x3))[:,1:-1],d3[:,None,1:-1])
    rows3=np.array(list(product(range(len(x3)-2),repeat=3)),int)
    direct3=FullMetricWeakForm(ContractedProductRule((one3,)*3,rows3,field3,coordinate_id='synthetic:three-coordinate-blocks')).project()
    blocks3,ref3,refmatrix3,e3,details3=contracted_blocks([axis3]*3,(2,1),field3,3,[-1]*3)
    block_rows3=np.array(list(product(range(3),repeat=2)),int)
    old=np.kron(np.kron(one3.values,one3.values),one3.values)
    new=np.kron(blocks3[0].values,blocks3[1].values);transform3=old.T@new
    full3=FullMetricWeakForm(ContractedProductRule(blocks3,block_rows3,field3,coordinate_id='synthetic:three-coordinate-blocks')).project()
    projected3={key:np.einsum('iv,...ij,jw->...vw',transform3,value,transform3,optimize=True) for key,value in direct3.items()}
    errors3={key:float(np.max(abs(value-full3[key]))) for key,value in projected3.items()}
    ctrl3=BlockPolynomialControl(field3,blocks3,block_rows3,ref3,refmatrix3,v3,mu3)
    controlled3=FullMetricWeakForm(ContractedProductRule(blocks3,block_rows3,ctrl3,coordinate_id='synthetic:three-coordinate-blocks'),
        reference_hamiltonian=ctrl3.hamiltonian,reference_field=ctrl3.reference_field).project()
    controlled3['dipole_debye']+=ctrl3.matrix
    control_errors3={key:float(np.max(abs(value-controlled3[key]))) for key,value in full3.items()}
    h31_error=float(np.max(abs(block_h31_operator(blocks3,block_rows3,hessian)-full3['coriolis_cm'])))
    if max(list(errors3.values())+list(control_errors3.values())+[h31_error])>1e-10:
        raise AssertionError((errors3,control_errors3,h31_error))
    report.update(three_coordinate_tensor_errors=errors3,three_coordinate_control_errors=control_errors3,
        multimode_H31_versus_exact_full_metric_error=h31_error)
    # The reference intentionally has a different affine density gradient
    # from the physical field. Only exact subtraction/addition may cancel it.
    coefficients=np.zeros((5,3,3));coefficients[0]=np.eye(3)
    for k in range(1,5):
        value=rng.normal(size=(3,3))*.003;coefficients[k]=value+value.T
    metric=Polynomial([[0,0,0],[1,0,0],[0,1,0],[0,0,2],[1,1,0]],coefficients)
    ell0=np.array([.02,-.03,.01]);ell1=rng.normal(size=(3,3))*.01;ell1=.5*(ell1+ell1.T)
    kinetic=BlockKineticPolynomialControl(field3,blocks3,block_rows3,v3,mu3,metric,ell0,ell1)
    exact3=FullMetricWeakForm(ContractedProductRule(blocks3,block_rows3,kinetic,coordinate_id='synthetic:three-coordinate-blocks'),
        reference_hamiltonian=kinetic.hamiltonian,reference_field=kinetic.reference_field).project()
    exact3['dipole_debye']+=kinetic.matrix
    kinetic_errors={key:float(np.max(abs(value-exact3[key]))) for key,value in full3.items()}
    if max(kinetic_errors.values())>1e-10:raise AssertionError(kinetic_errors)
    report['block_quadratic_metric_affine_density_control_errors']=kinetic_errors
    transform,_=np.linalg.qr(rng.normal(size=(len(block_rows3),5)))
    cached=BlockKineticPolynomialControl(field3,blocks3,block_rows3,v3,mu3,metric,ell0,ell1,
        exact_matrices=(kinetic.hamiltonian,kinetic.matrix))
    partial=FullMetricWeakForm(ContractedProductRule(blocks3,block_rows3,cached,coordinate_id='synthetic:three-coordinate-blocks'),
        reference_hamiltonian=cached.hamiltonian,reference_field=cached.reference_field).project(transform=transform)
    partial['dipole_debye']+=np.einsum('iv,aij,jw->avw',transform,cached.matrix,transform)
    partial_errors={key:float(np.max(abs(np.einsum('iv,...ij,jw->...vw',transform,value,transform)-partial[key]))) for key,value in full3.items()}
    if max(partial_errors.values())>1e-10:raise AssertionError(partial_errors)
    report['cached_control_further_contraction_errors']=partial_errors
    from project_block_h31 import project_block_h31
    h31_projected=project_block_h31(blocks3,block_rows3,hessian,transform)
    h31_projected_error=float(np.max(abs(h31_projected-np.einsum('iv,aij,jw->avw',transform,full3['coriolis_cm'],transform))))
    if h31_projected_error>1e-10:raise AssertionError(h31_projected_error)
    report['projected_H31_without_full_product_matrix_error']=h31_projected_error
    from rovib_block_sampling import sample_block_marginals
    weights=rng.random(len(block_rows3));weights/=weights.sum()
    ids,probability=sample_block_marginals(blocks3,block_rows3,weights,18,571)
    margins=[]
    for b,block in enumerate(blocks3):
        levels=np.bincount(block_rows3[:,b],weights=weights,minlength=block.values.shape[1])
        density=abs(block.values)**2;density/=density.sum(axis=0)[None,:]
        margins.append(density@levels)
    expected=.9*np.outer(*margins)+.1/(len(margins[0])*len(margins[1]))
    masses_error=float(np.max(abs(probability-expected[ids[:,0],ids[:,1]])))
    histogram=np.zeros_like(expected);np.add.at(histogram,(ids[:,0],ids[:,1]),1/len(ids))
    histogram_error=float(np.max(abs(histogram-expected)))
    if masses_error>1e-14 or abs(expected.sum()-1)>1e-12 or histogram_error>2e-3:raise AssertionError((masses_error,histogram_error))
    report['conditional_multimode_sampler']=dict(joint_mass_error=masses_error,maximum_histogram_error=histogram_error,
        samples=len(ids),full_tensor_nodes=expected.size,uniform_fraction=.1)
    asymmetric=[]
    for block in blocks3:
        rotation,_=np.linalg.qr(rng.normal(size=(block.values.shape[1],)*2))
        asymmetric.append(ContractedQuadratureBlock(block.coordinates,block.values@rotation,block.derivatives@rotation))
    ids,probability=sample_block_marginals(asymmetric,block_rows3,weights,18,573,antithetic=True)
    margins=[]
    for b,block in enumerate(asymmetric):
        levels=np.bincount(block_rows3[:,b],weights=weights,minlength=block.values.shape[1])
        density=abs(block.values)**2;density/=density.sum(axis=0)[None,:]
        margins.append(density@levels)
    expected=.9*np.outer(*margins)+.1/(len(margins[0])*len(margins[1]))
    asymmetry=float(np.max(abs(expected-expected[::-1,::-1])))
    expected=.5*(expected+expected[::-1,::-1]);histogram=np.zeros_like(expected)
    np.add.at(histogram,(ids[:,0],ids[:,1]),1/len(ids))
    mass_error=float(np.max(abs(probability-expected[ids[:,0],ids[:,1]])))
    histogram_error=float(np.max(abs(histogram-expected)))
    odd=asymmetric[0].coordinates[ids[:,0],0]
    odd_error=float(abs(np.mean(odd/probability)))
    if mass_error>1e-14 or histogram_error>2e-3 or odd_error>1e-9 or asymmetry<1e-5:
        raise AssertionError((mass_error,histogram_error,odd_error,asymmetry))
    report['antithetic_asymmetric_proposal']=dict(joint_mass_error=mass_error,histogram_error=histogram_error,
        odd_integral_error=odd_error,original_proposal_asymmetry=asymmetry,samples=len(ids))
    from rovib_projected_property_control import projected_metric_properties,controlled_properties
    from rovib_kinetic_polynomial_control import CoefficientPolynomial
    terms={}
    for k in range(3):
        for l in range(k+1):
            powers=np.zeros(3,int);powers[k]+=1;powers[l]+=1
            terms[tuple(powers)]=hessian[:,:,k,l]*(.5 if k==l else 1)
    mixed=CoefficientPolynomial(terms);rotation=CoefficientPolynomial({(0,0,0):np.eye(3)})
    cc,rr=projected_metric_properties(mixed,rotation,blocks3,block_rows3,transform)
    control_rule=ContractedProductRule(blocks3,block_rows3,cached,coordinate_id='synthetic:three-coordinate-blocks')
    cc,rr,dd=controlled_properties(control_rule,transform,mixed,rotation,cc,rr)
    dd+=np.einsum('iv,aij,jw->avw',transform,cached.matrix,transform)
    property_errors={key:float(np.max(abs(value-np.einsum('iv,...ij,jw->...vw',transform,full3[key],transform))))
        for key,value in [('coriolis_cm',cc),('rotational_cm',rr),('dipole_debye',dd)]}
    if max(property_errors.values())>1e-10:raise AssertionError(property_errors)
    report['projected_full_metric_property_control_errors']=property_errors
    from rovib_batched_transform import BatchedContractedProductRule
    optimized=FullMetricWeakForm(BatchedContractedProductRule(blocks3,block_rows3,cached,coordinate_id='synthetic:three-coordinate-blocks'),
        reference_hamiltonian=cached.hamiltonian,reference_field=cached.reference_field).project(transform=transform)
    optimized['dipole_debye']+=np.einsum('iv,aij,jw->avw',transform,cached.matrix,transform)
    batched_errors={key:float(np.max(abs(value-optimized[key]))) for key,value in partial.items()}
    if max(batched_errors.values())>1e-10:raise AssertionError(batched_errors)
    report['batched_derivative_transform_errors']=batched_errors
    from rovib_parallel_reference import ParallelBlockKineticPolynomialControl
    parallel=ParallelBlockKineticPolynomialControl(field3,blocks3,block_rows3,v3,mu3,metric,ell0,ell1,workers=3)
    parallel_errors=dict(hamiltonian_cm=float(np.max(abs(parallel.hamiltonian-kinetic.hamiltonian))),
        dipole_debye=float(np.max(abs(parallel.matrix-kinetic.matrix))))
    if max(parallel_errors.values())>1e-10:raise AssertionError(parallel_errors)
    report['parallel_spectator_support_assembly_errors']=parallel_errors
    from rovib_sparse_transform import SparseTransformedProductRule
    structured=np.zeros((len(block_rows3),4),complex)
    for ids,cols in ((np.arange(4),np.arange(2)),(np.arange(4,len(block_rows3)),np.arange(2,4))):
        q,_=np.linalg.qr(rng.normal(size=(len(ids),2))+1j*rng.normal(size=(len(ids),2)))
        structured[np.ix_(ids,cols)]=q
    old=FullMetricWeakForm(ContractedProductRule(blocks3,block_rows3,cached,coordinate_id='synthetic:three-coordinate-blocks'),
        reference_hamiltonian=cached.hamiltonian,reference_field=cached.reference_field).project(transform=structured)
    newrule=SparseTransformedProductRule(blocks3,block_rows3,cached,coordinate_id='synthetic:three-coordinate-blocks')
    new=FullMetricWeakForm(newrule,reference_hamiltonian=cached.hamiltonian,reference_field=cached.reference_field).project(transform=structured)
    sparse_errors={key:float(np.max(abs(old[key]-new[key]))) for key in old}
    if max(sparse_errors.values())>1e-10 or newrule.diagnostics['exact_transform_support_groups']!=2:raise AssertionError(sparse_errors)
    report['exact_zero_support_transform_errors']=sparse_errors
    from types import SimpleNamespace
    from rovib_native_kinetic_field import NativePolynomialKineticField
    nonstationary=Polynomial(np.vstack((v3.powers,[1,0,0])),np.r_[v3.coefficients,.07])
    def full_nonstationary(q):
        f=field3(q)
        return RovibPointField(f.metric_cm,f.log_density_gradient,nonstationary(q),mu3(q),f.coordinate_id,f.provenance)
    nscontrol=BlockKineticPolynomialControl(full_nonstationary,blocks3,block_rows3,nonstationary,mu3,metric,ell0,ell1)
    geometry=SimpleNamespace(curvilinear=lambda q:(q,dict(kinetic_cm=field3(q).metric_cm),field3(q).log_density_gradient))
    native=NativePolynomialKineticField(SimpleNamespace(chart='curvilinear',polynomial_chart='curvilinear',
        potential=nonstationary,dipole=mu3,geometry=geometry),np.arange(3),nscontrol)
    exact_ns=FullMetricWeakForm(ContractedProductRule(blocks3,block_rows3,full_nonstationary,coordinate_id='synthetic:three-coordinate-blocks')).project(transform=structured)
    controlled_ns=FullMetricWeakForm(SparseTransformedProductRule(blocks3,block_rows3,native,coordinate_id='synthetic:three-coordinate-blocks'),
        reference_hamiltonian=nscontrol.hamiltonian,reference_field=native.reference_field).project(transform=structured)
    controlled_ns['dipole_debye']+=np.einsum('iv,aij,jw->avw',structured.conj(),nscontrol.matrix,structured)
    ns_errors={key:float(np.max(abs(exact_ns[key]-controlled_ns[key]))) for key in exact_ns}
    if max(ns_errors.values())>1e-10:raise AssertionError(ns_errors)
    report['native_kinetic_only_reference_with_nonzero_force_errors']=ns_errors
    from rovib_fused_projection import fused_projection
    cc,rr=projected_metric_properties(mixed,rotation,blocks3,block_rows3,structured)
    fused_producer=FullMetricWeakForm(SparseTransformedProductRule(blocks3,block_rows3,native,coordinate_id='synthetic:three-coordinate-blocks'),
        reference_hamiltonian=nscontrol.hamiltonian,reference_field=native.reference_field)
    fused=fused_projection(fused_producer,structured,mixed,rotation,cc,rr)
    fused['dipole_debye']+=np.einsum('iv,aij,jw->avw',structured.conj(),nscontrol.matrix,structured)
    fused_errors={key:float(np.max(abs(exact_ns[key]-fused[key]))) for key in exact_ns}
    if max(fused_errors.values())>1e-10:raise AssertionError(fused_errors)
    report['fused_projection_complex_nonstationary_tensor_errors']=fused_errors
    (a.campaign/'multimode_block_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
