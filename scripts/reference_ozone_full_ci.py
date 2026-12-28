"""Oracle full three-coordinate reference on the unchanged published ozone PES.

Explicit user authorization, 22 November: full CI is allowed for this ozone
reference. It is not the production recipe for larger molecules. Uses exact
saved kinetic products and existing tensor quadrature/eigensolver owners.
"""
import argparse,json,time
from itertools import product
from pathlib import Path
import numpy as np
from scipy.special import roots_hermite,eval_hermite,factorial
from scipy.sparse.linalg import LinearOperator,eigsh
from full_metric_benchmark_common import require_compute_host
from benchmark_reduced_ozone import published_surfaces,eckart_dipole_surface,BA,AMU,CM


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    host=require_compute_host()
    import torch
    torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
    from matrix_trinity.polyspherical_kinetic import BondFixedKinetic,project_kinetic_sop,apply_modal_products
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
    data=np.load(a.output/'reference_derivatives.npz');eq=data['equilibrium']
    pes,raw_dipole=published_surfaces(a.source)
    dipole=eckart_dipole_surface(raw_dipole,eq)
    owner=BondFixedKinetic(((0,1),(0,2)),[15.99491461957]*3)
    ellscale=np.sqrt(np.diag(data['g0'])/AMU/np.sqrt(np.diag(data['g0'])*np.diag(data['f2'])/AMU))
    rows=[]
    for size,nq in [(8,22),(10,26),(12,30),(14,34)]:
        file=a.output/f'full_ci_{size}_{nq}.npz'
        saved=np.load(file) if file.exists() else None
        if saved is not None and json.loads(str(saved['report'])).get('common_dipole_frame')=='Eckart':
            rows.append(json.loads(str(saved['report']))); print('RESUMED',rows[-1],flush=True);continue
        start=time.perf_counter();axis,weights=roots_hermite(nq);axes=[];functions=[]
        for i in range(3):
            b=np.array([eval_hermite(n,axis)/np.sqrt(2.**n*factorial(n)*np.sqrt(np.pi)) for n in range(size+1)])
            derivative=np.array([(np.sqrt(2*n)*b[n-1] if n else 0)-axis*b[n] for n in range(size)])/ellscale[i]
            values=b[:size].T*np.sqrt(weights[:,None]);derivative=derivative.T*np.sqrt(weights[:,None])
            native=eq[i]+ellscale[i]*axis
            if native.min()<=0 or (i==2 and native.max()>=np.pi):raise ValueError('Reference quadrature leaves physical native domain')
            loggrad=2/native if i<2 else np.cos(native)/np.sin(native)
            axes.append(dict(native_points=native,values=values,derivatives=derivative,native_jacobian=np.ones(nq),log_volume_gradient=loggrad))
            functions.append(values.T)
        kinetic=project_kinetic_sop(owner,axes,kinetic_conversion=CM*BA**2/AMU)['hamiltonian']
        dimensions=(size,)*3;basis=np.array(list(product(range(size),repeat=3)))
        def action(x):return np.real_if_close(apply_modal_products(kinetic,x,dimensions))
        reference=LinearOperator((len(basis),)*2,matvec=action,matmat=action,rmatvec=action,dtype=float)
        grid=np.stack(np.meshgrid(*[x['native_points'] for x in axes],indexing='ij'),-1).reshape(-1,3)
        with torch.no_grad():
            potential=(pes(torch.tensor(grid))-pes(torch.tensor(eq))).numpy()*CM
        operator=NativeTensorQuadratureOperator(basis,functions,potential,reference=reference,maximum_workspace_bytes=2*1024**3)
        if saved is None:
            e,u=eigsh(operator,k=5,which='SA',tol=1e-10,v0=np.random.default_rng(20261122).normal(size=len(basis)))
            take=np.argsort(e);e=e[take];u=u[:,take]
        else:
            e,u=saved['energies_cm'],saved['vectors']
        wave=operator.evaluate_grid(u)
        # A source-frame moment is an unqualified diagnostic; coordinate-
        # dependent rotations cannot be moved outside the transition integral.
        with torch.no_grad(): dms=np.vstack([torch.vmap(dipole)(torch.tensor(chunk)).numpy() for chunk in np.array_split(grid,max(1,int(np.ceil(len(grid)/2048))))])
        moments=np.einsum('s,sr,sc->rc',wave[:,0],wave,dms)
        strengths=np.sum(abs(moments)**2,axis=1)
        residual=np.linalg.norm(operator@u-u*e,axis=0)
        report=dict(host=host,basis=size,quadrature=nq,products=len(basis),origins_cm=(e-e[0]).tolist(),
            band_strengths_km_mol=(IR_TRANSITION_FACTOR*(e-e[0])*strengths).tolist(),
            common_dipole_frame='Eckart',intensity_scope='vibrational band strengths in common Eckart frame; resolved rotational lines separate',
            residuals_cm=residual.tolist(),seconds=time.perf_counter()-start,
            potential='published full analytic PES1',kinetic='full bond-fixed metric and physical density',diagonal_stretch_quartic_ci=False)
        np.savez(file,report=json.dumps(report),energies_cm=e,vectors=u)
        rows.append(report);(a.output/'full_ci_report.json').write_text(json.dumps(rows,indent=2)+'\n');print('FULL_CI',report,flush=True)





def build_complete_ozone_operator(data, source, size, nq):
    """Shared full-PES tensor action and all rotational vertices, no refit."""
    import torch
    from matrix_trinity.polyspherical_kinetic import BondFixedKinetic,project_kinetic_sop,apply_modal_products
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    eq=data['equilibrium'];pes,raw_dipole=published_surfaces(source)
    kinetic_owner=BondFixedKinetic(((0,1),(0,2)),[15.99491461957]*3)
    lengths=np.sqrt(np.diag(data['g0'])/AMU/np.sqrt(np.diag(data['g0'])*np.diag(data['f2'])/AMU))
    x,w=roots_hermite(nq);axes=[];functions=[]
    for i in range(3):
        table=np.array([eval_hermite(n,x)/np.sqrt(2.**n*factorial(n)*np.sqrt(np.pi)) for n in range(size+1)])
        deriv=np.array([(np.sqrt(2*n)*table[n-1] if n else 0)-x*table[n] for n in range(size)])/lengths[i]
        values=table[:size].T*np.sqrt(w[:,None]);deriv=deriv.T*np.sqrt(w[:,None]);native=eq[i]+lengths[i]*x
        ell=2/native if i<2 else np.cos(native)/np.sin(native)
        axes.append(dict(native_points=native,values=values,derivatives=deriv,native_jacobian=np.ones(nq),log_volume_gradient=ell));functions.append(values.T)
    sop=project_kinetic_sop(kinetic_owner,axes,kinetic_conversion=CM*BA**2/AMU)
    shape=(size,)*3;basis=np.array(list(product(range(size),repeat=3)));n=len(basis)
    def action(terms,real=False):
        def apply(x):
            r=apply_modal_products(terms,x,shape)
            return np.real_if_close(r) if real else r
        return LinearOperator((n,n),matvec=apply,matmat=apply,rmatvec=apply,dtype=float if real else complex)
    kinetic=action(sop['hamiltonian'],True)
    grid=np.stack(np.meshgrid(*[v['native_points'] for v in axes],indexing='ij'),-1).reshape(-1,3)
    with torch.no_grad():v=(pes(torch.tensor(grid))-pes(torch.tensor(eq))).numpy()*CM
    h=NativeTensorQuadratureOperator(basis,functions,v,reference=kinetic,maximum_workspace_bytes=2*1024**3)
    linear=[action(t) for t in sop['coriolis']];quadratic=[[action(t) for t in row] for row in sop['rotational']]
    return h,linear,quadratic,grid,raw_dipole

def normal_character_polynomials(q):
    """Common harmonic normal-coordinate labels, no measured assignments."""
    return np.stack((q[:,0],q[:,1],q[:,2],q[:,0]**2,q[:,0]*q[:,1],q[:,0]*q[:,2]),axis=1)


def ozone_normal_mapping(data):
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    field=SonicVPT2Input(data['f2'],data['f3'],data['f4'],data['g0'],data['g1'],data['g2'],0.)
    frequencies,mapping,*_=_modalize_sonic_field(field)
    displacement=mapping/(np.sqrt(frequencies*CM)/HESSIAN_EIGENVALUE_TO_CM)[None,:]
    return field,frequencies,displacement


def assign_extended_bands(origins,intensities,character):
    from matrix_pdvci.recycled_roots import assign_roots_by_overlap_and_character
    roots,tracking=assign_roots_by_overlap_and_character(character[:,1:],None)
    roots=roots+1
    labels=('nu2','nu3','nu1','2nu2','nu2+nu3','nu1+nu2')
    states=((1,0,0),(0,1,0),(0,0,1),(2,0,0),(1,1,0),(1,0,1))
    return [dict(label=label,normal_state=state,root=int(root),origin_cm=float(origins[root]),
        intensity_km_mol=float(intensities[root]),character_fraction=float(character[i,root]/max(sum(character[i,1:]),1e-30)))
        for i,(label,state,root)in enumerate(zip(labels,states,roots))]


def extended_reference(source,output):
    """Extend the existing full-PES reference to the requested low overtones."""
    import torch
    from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
    host=require_compute_host();source=Path(source);output=Path(output)
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
    data=np.load(output/'reference_derivatives.npz');_,_,displacement=ozone_normal_mapping(data)
    rows=[]
    for size,nq in ((12,30),(14,34),(16,38)):
        path=output/f'full_ci_extended_{size}_{nq}.npz'
        if path.exists():
            saved=np.load(path);row=json.loads(str(saved['report']));rows.append(row);continue
        start=time.perf_counter();h,_,_,grid,raw=build_complete_ozone_operator(data,source,size,nq)
        old_path=output/f'full_ci_{size}_{nq}.npz';rng=np.random.default_rng(20261124)
        initial=rng.normal(size=h.shape[0])
        if old_path.exists():
            old=np.load(old_path);initial=old['vectors'].sum(axis=1)+1e-4*initial/np.linalg.norm(initial)
        e,u=eigsh(h,k=12,which='SA',tol=1e-11,v0=initial);order=np.argsort(e);e=e[order];u=u[:,order]
        residual=np.linalg.norm(h@u-u*e,axis=0)
        if max(residual)>1e-6:raise ValueError('Extended full-PES eigenpair residual exceeds tolerance')
        wave=h.evaluate_grid(u);dipole=eckart_dipole_surface(raw,data['equilibrium'])
        with torch.no_grad():mu=np.vstack([torch.vmap(dipole)(torch.tensor(chunk)).numpy()for chunk in np.array_split(grid,max(1,int(np.ceil(len(grid)/2048))))])
        moments=np.einsum('s,sr,sc->rc',wave[:,0],wave,mu)
        origins=e-e[0];intensity=IR_TRANSITION_FACTOR*origins*np.sum(abs(moments)**2,axis=1)
        q=(grid-data['equilibrium'])@np.linalg.inv(displacement).T
        chars=abs(np.einsum('s,sr,sc->cr',wave[:,0],wave,normal_character_polynomials(q)))**2
        bands=assign_extended_bands(origins,intensity,chars)
        row=dict(host=host,basis=size,quadrature=nq,products=h.shape[0],bands=bands,
            maximum_eigenpair_residual_cm=float(max(residual)),seconds=time.perf_counter()-start,
            potential='unchanged published PES1',dipole_frame='common Eckart',kinetic='full bond-fixed metric and measure')
        np.savez(path,report=json.dumps(row),energies_cm=e,vectors=u,transition_moments=moments,character_weights=chars)
        rows.append(row);print('EXTENDED_FULL_REFERENCE',json.dumps(row),flush=True)
        (output/'full_ci_extended_report.json').write_text(json.dumps(rows,indent=2)+'\n')
    (output/'full_ci_extended_report.json').write_text(json.dumps(rows,indent=2)+'\n')
    return rows


if __name__=='__main__':
    import sys
    if '--extended-bands' in sys.argv:
        parser=argparse.ArgumentParser();parser.add_argument('--extended-bands',action='store_true')
        parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();extended_reference(args.source,args.output)
    else:main()
