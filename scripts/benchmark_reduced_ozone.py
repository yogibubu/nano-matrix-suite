"""Oracle-only reduced ZAFF / diagonal-VPT2-DVR / PDVCI ozone comparison.

Published PES1/DMS: Polyansky et al. JQSRT 210 (2018) 127, SI mmc2.zip.
All derivatives of the reference PES are independent automatic derivatives.
The production reduced fit sees energies and native gradients only.
"""
import argparse, ctypes, hashlib, json, os, re, subprocess, time
from itertools import combinations_with_replacement, product
from math import factorial
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_legendre
from full_metric_benchmark_common import require_compute_host

CM=219474.6313705; BA=.529177210903; AMU=1822.888486209


def published_surfaces(source):
    import torch
    text=(source/'pot_o3_pes1.f').read_text()
    pattern=r'([+-]?\s*\d+\.\d*[Dd][+-]\d+)\*xs1\*\*(\d+)\*xs2\*\*(\d+)\*xst\*\*(\d+)'
    coeff=[(float(c.replace(' ', '').replace('D','e').replace('d','e')),int(i),int(j),int(k))
           for c,i,j,k in re.findall(pattern,text)]
    if len(coeff)<30: raise ValueError('Incomplete published PES polynomial')
    def pes(q):
        r1,r2,th=q.unbind(-1)
        te=116.8800*np.pi/180
        x1=(r1+r2)/2-1.282; x2=(r1-r2)/2; xt=torch.cos(th)-np.cos(te)
        polynomial=sum(c*x1**i*x2**j*xt**k for c,i,j,k in coeff[1:])
        wall=sum(11500*(torch.exp(-3.31*(r-1.282))-1)**2 for r in (r1,r2))
        roo=torch.sqrt(r1*r1+r2*r2-2*r1*r2*torch.cos(th))
        return (coeff[0][0]+polynomial*torch.exp(-2.15*((r1-1.282)**2+(r2-1.282)**2))
            +.8e6*torch.exp(-3.20164303995*roo)+wall+torch.exp(-10*(th-te)))/219474.624
    dms_text=(source/'O3.DMS.f90').read_text().split('! Calculation og muY')
    powers=[]
    for component,filename in zip(dms_text,['pot.fit.muX','pot.fit.muY']):
        numbers=[float(row.split()[1].replace('D','e')) for row in (source/filename).read_text().splitlines()[1:] if row.strip()]
        matches=re.findall(r'xp\(\s*(\d+)\)\s*\*xs1\*\*(\d+)\s*\*xs2\*\*(\d+)\s*\*xst\*\*(\d+)',component)
        if len(matches)!=246 or len(numbers)!=246: raise ValueError('Incomplete published DMS')
        powers.append([(numbers[int(n)-1],int(i),int(j),int(k)) for n,i,j,k in matches])
    def dipole(q):
        r1,r2,th=q.unbind(-1)
        x1=(r1+r2)/(2*BA)-2.4111; x2=(r1-r2)/(2*BA); xt=float(np.float32(116.8))/180*3.1416-th
        return torch.stack([sum(c*x1**i*x2**j*xt**k for c,i,j,k in comp if c!=0.) for comp in powers],-1)
    return pes,dipole


def eckart_dipole_surface(raw_dipole, eq):
    import torch
    from matrix_dvr.eckart_jet import local_eckart_rotation_torch
    def geometry(q):
        zero=q[0]*0
        xyz=torch.stack((torch.stack((zero,zero,zero)),
            torch.stack((zero,zero,q[0])),
            torch.stack((q[1]*torch.sin(q[2]),zero,q[1]*torch.cos(q[2])))))
        return xyz-xyz.mean(0)
    reference_geometry=geometry(torch.tensor(eq))
    masses_t=torch.ones(3)*15.99491461957
    def dipole(q):
        mu=raw_dipole(q);half=q[2]/2;zero=q[0]*0
        native=torch.stack((mu[0]*torch.sin(half)+mu[1]*torch.cos(half),zero,
                            mu[0]*torch.cos(half)-mu[1]*torch.sin(half)))
        rotation=local_eckart_rotation_torch(geometry(q),reference_geometry,masses_t)
        rotated=native@rotation
        return rotated
    return dipole


def numpy_derivatives(function,point,order):
    import torch
    f=function
    for _ in range(order): f=torch.func.jacfwd(f)
    return f(torch.tensor(point,dtype=torch.float64)).detach().numpy()


def polynomial_terms(tensors, *, component=None, mixed_only=False, reduced=False, modes=None):
    from matrix_pdvci import ProductTerm
    terms=[]; n=len(tensors[1]) if component is None else tensors[1].shape[-1]
    for rank,tensor in enumerate(tensors):
        if component is not None: tensor=tensor[component]
        if rank==0:
            if not mixed_only: terms.append(ProductTerm(float(tensor),()))
            continue
        for indices in combinations_with_replacement(range(n),rank):
            support=set(indices)
            if mixed_only and len(support)<2: continue
            if reduced and rank==4 and len(support)>2: continue
            powers=tuple(indices.count(i) for i in range(n))
            c=float(tensor[indices])/np.prod([factorial(p) for p in powers])
            if abs(c)>1e-12:
                factors=tuple((i,'q'+str(p)) for i,p in enumerate(powers) if p)
                if modes is None:terms.append(ProductTerm(c,factors))
                else:
                    from matrix_pdvci.reduced_internal import graded_product_terms
                    order=max(0,(4-rank) if component is None else (3-rank))
                    terms.extend(graded_product_terms(c,factors,modes,order))
    return terms


def make_bend(mode_reference,fitted,g0,g1,g2,*,retained=10,count=48,width=.45):
    from matrix_dvr.sine_galerkin import sine_dvr_axis
    from matrix_pdvci import contracted_dvr_mode
    z,w=roots_legendre(3*count); nodes=mode_reference[2]+width*z; weights=width*w
    bounds=(mode_reference[2]-width,mode_reference[2]+width)
    axis=sine_dvr_axis(bounds,count,evaluation_points=nodes)
    b=axis['values']*np.sqrt(weights[:,None]); d=axis['derivatives']*np.sqrt(weights[:,None])
    q=nodes-mode_reference[2]
    metric=g0+g1*q+.5*g2*q*q
    if np.any(metric<=0):raise ValueError('Bend metric loses positivity inside the acquired domain')
    kinetic=.5*d.T@(metric[:,None]*d)
    grid=axis['nodes']; displaced=grid-mode_reference[2]
    values=[]
    for t in grid:
        point=mode_reference.copy();point[2]=t;values.append((fitted.energy(point)-fitted.energy_reference)*CM)
    primitive={'p':-1j*b.T@d}
    for k in (1,2):
        primitive[f'p_q{k}_p']=d.T@((q**k)[:,None]*d)
    primitive['p_q']=1j*d.T@(q[:,None]*b)
    primitive['q_p']=-1j*b.T@(q[:,None]*d)
    primitive['p_p']=d.T@d
    primitive['p_q_p']=d.T@(q[:,None]*d)
    primitive['p_q_q'] = 1j*d.T@((q*q)[:,None]*b)
    primitive['q_q_p'] = -1j*b.T@((q*q)[:,None]*d)
    primitive['q_p_q'] = (primitive['p_q_q']+primitive['q_q_p'])/2
    primitive['p_q_q_p']=d.T@((q*q)[:,None]*d)
    mode=contracted_dvr_mode(displaced,kinetic,np.array(values),label='angle',active_size=3,
        virtual_size=retained,primitive_momentum=primitive['p'],primitive_operators=primitive,store_primitive_vectors=True)
    return mode


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True);a=parser.parse_args()
    host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
    from matrix_zaff.incremental import InternalCoordinate
    from matrix_zaff.reduced_internal import reduced_internal_catalog,plan_reduced_acquisition,fit_reduced_internal
    from matrix_pdvci import ProductOperator,ProductTerm,product_states
    from matrix_pdvci.reduced_internal import perturbative_stretch_mode,solve_reduced_residual_control as solve_reduced_pdvci
    from matrix_pdvci.curvilinear import CurvilinearMetricExpansion,curvilinear_metric_terms
    from matrix_trinity.polyspherical_kinetic import BondFixedKinetic
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,_modalize_sonic_field
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,sonic_gvpt2_spectrum
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    source=a.source.resolve();pes,dipole=published_surfaces(source)
    source_hash=hashlib.sha256(b''.join((source/n).read_bytes() for n in ['pot_o3_pes1.f','O3.DMS.f90','pot.fit.muX','pot.fit.muY'])).hexdigest()
    def value_gradient(x):
        q=torch.tensor(x,requires_grad=True);e=pes(q);g=torch.autograd.grad(e,q)[0]
        return float(e.detach()),g.detach().numpy()
    eq=minimize(value_gradient,[1.272,1.272,np.deg2rad(116.78)],jac=True,method='BFGS',options={'gtol':1e-13}).x
    for _ in range(3):
        _,force=value_gradient(eq)
        eq=eq-np.linalg.solve(numpy_derivatives(pes,eq,2),force)
    e0,force=value_gradient(eq)
    if np.max(abs(force))>1e-9:raise ValueError('Published PES minimum not stationary')
    print('EQUILIBRIUM',eq.tolist(),force.tolist(),flush=True)
    # Independent original Fortran evaluation, without changing published routines.
    wrapper=source/'wrapper.f90'
    wrapper.write_text('''subroutine value_c(v,r1,r2,th) bind(C)\nuse iso_c_binding\nreal(c_double),value::r1,r2,th\nreal(c_double)::v\ncall poten(v,r1,r2,th)\nend\nsubroutine dip_c(y,x,r1,r2,ct) bind(C)\nuse iso_c_binding\nreal(c_double),value::r1,r2,ct\nreal(c_double)::y,x\ncall DIPS(y,x,r1,r2,ct)\nend\n''')
    library=source/'published.so'
    subprocess.run(['gfortran','-shared','-fPIC','-O2','-ffixed-line-length-none',str(source/'pot_o3_pes1.f'),str(source/'O3.DMS.f90'),str(wrapper),'-o',str(library)],check=True)
    lib=ctypes.CDLL(str(library));D=ctypes.c_double;P=ctypes.POINTER(D)
    lib.value_c.argtypes=[P,D,D,D];lib.dip_c.argtypes=[P,P,D,D,D]
    old=os.getcwd();os.chdir(source);errors=[]
    for off in [[0,0,0],[.015,-.01,.025],[-.01,.02,-.02]]:
        q=eq+off;v=D();x=D();y=D();lib.value_c(ctypes.byref(v),*map(float,q));lib.dip_c(ctypes.byref(y),ctypes.byref(x),q[0]/BA,q[1]/BA,np.cos(q[2]))
        errors.append([abs(v.value/219474.624-float(pes(torch.tensor(q)))),float(np.max(abs(np.array([x.value,y.value])-dipole(torch.tensor(q)).detach().numpy())))])
    os.chdir(old)
    if np.max(errors)>1e-10:raise ValueError(('Published Fortran/Python mismatch',errors))
    # Published DMS components live in a moving bond-bisector frame.
    # Transport to the common local Eckart frame before differentiating.
    dipole=eckart_dipole_surface(dipole,eq)
    t=time.perf_counter();field_tensors=[np.array(e0)]+[numpy_derivatives(pes,eq,k) for k in range(1,5)];full_acq=time.perf_counter()-t
    kinetic=BondFixedKinetic(((0,1),(0,2)),[15.99491461957]*3)
    sop=kinetic.metric_sop()
    def metric(q):
        entries=[]
        for i in range(3):
            row=[]
            for j in range(3):
                terms=sop[min(i,j),max(i,j)].terms
                v=q[0]*0
                for key,c in terms.items():
                    term=q[0]*0+c
                    for axis,kind,power in key:
                        z=q[axis] if kind=='r' else (torch.sin(q[axis]) if kind=='sin' else torch.cos(q[axis]))
                        term=term*z**power
                    v=v+term
                row.append(v)
            entries.append(torch.stack(row))
        return torch.stack(entries)*BA**2
    g=[numpy_derivatives(metric,eq,k) for k in range(3)]
    dip=[dipole(torch.tensor(eq)).detach().numpy()]+[numpy_derivatives(dipole,eq,k) for k in range(1,4)]
    np.savez(a.output/'reference_derivatives.npz',equilibrium=eq,**{f'f{k}':v for k,v in enumerate(field_tensors)},**{f'g{k}':v for k,v in enumerate(g)},**{f'd{k}':v for k,v in enumerate(dip)})
    field=SonicVPT2Input(field_tensors[2],field_tensors[3],field_tensors[4],g[0],g[1],g[2],0.)
    t=time.perf_counter();gv=solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='gdv');gvtime=time.perf_counter()-t
    freqs,mapping,*_=_modalize_sonic_field(field)
    gamma=np.sqrt(freqs*CM)/HESSIAN_EIGENVALUE_TO_CM;disp=mapping/gamma[None,:]
    dp=SonicPropertyDerivatives(np.einsum('ca,ai->ci',dip[1],disp),np.einsum('cab,ai,bj->cij',dip[2],disp,disp),np.einsum('dabc,ai,bj,ck->dijk',dip[3],disp,disp,disp))
    gs=sonic_gvpt2_spectrum(gv,dipole=dp,field=field)
    print('GVPT2',gv.fundamentals_cm.tolist(),flush=True)
    cases=[]
    for h in (.01,.005,.0025,.00125):
        coordinates=tuple(InternalCoordinate('R'+str(i),'inverse_distance',float(eq[i]),(.9,1.65),4,switch=(1.7,2.5),unit='angstrom') for i in range(2))+(InternalCoordinate('theta','cosine_angle',float(eq[2]),(float(eq[2]-.5),float(eq[2]+.5)),6),)
        catalog=reduced_internal_catalog(coordinates,['bond','bond','angle'],[(0,1),(0,2),(1,0,2)],permutation_generators=((1,0,2),))
        plan=plan_reduced_acquisition(catalog,[h,h,h],maximum_points=48)
        # Finite acquired angular support for the DVR, never extrapolate.
        wide=[]
        for delta in np.linspace(-.5,.5,12):
            q=eq.copy();q[2]+=delta;wide.append(q)
        t=time.perf_counter();observations=[value_gradient(q) for q in plan['points']];acqtime=time.perf_counter()-t
        extensions=[dict(axis=2,points=wide,energies=[value_gradient(q)[0] for q in wide],gradients=[value_gradient(q)[1] for q in wide])]
        t=time.perf_counter();model,fit=fit_reduced_internal(catalog,plan,[o[0] for o in observations],[o[1] for o in observations],energy_reference=e0,source_sha256=source_hash,diagonal_extensions=extensions);fittime=time.perf_counter()-t
        np.savez(a.output/f'acquisition_h{h}.npz',points=plan['points'],energies=[x[0] for x in observations],gradients=[x[1] for x in observations],steps=plan['steps'],wide_points=wide,wide_energies=extensions[0]['energies'],wide_gradients=extensions[0]['gradients'])
        controls=[]
        for delta in np.linspace(-.48,.48,11):
            q=eq.copy();q[2]+=delta;controls.append((model.energy(q)-value_gradient(q)[0])*CM)
        rf=[np.array(e0)]
        for rank in range(1,5):
            tensor=np.zeros((3,)*rank)
            for inds in product(range(3),repeat=rank):
                if rank==4 and len(set(inds))>2:continue
                tensor[inds]=model.derivative(eq,[inds.count(i) for i in range(3)])
            rf.append(tensor)
        (a.output/f'reduced_field_h{h}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        print('FIT',h,fit,'bend_control_cm',max(abs(np.array(controls))),flush=True)
        for levels,grid in [(6,40),(8,56),(10,72)]:
            t=time.perf_counter()
            modes=tuple(perturbative_stretch_mode(rf[2][i,i],rf[3][i,i,i],rf[4][i,i,i,i],g[0][i,i]/AMU,label='R'+str(i),retained=levels) for i in range(2))+(make_bend(eq,model,*[v[(2,)* (k+2)]*CM/AMU for k,v in enumerate(g)],retained=levels,count=grid),)
            print('LOCAL_REFERENCES',[(m.label,m.energies_cm[:4].tolist(),{k:v for k,v in m.metadata.items() if k in {'f2','f3','f4','harmonic_cm'}}) for m in modes],flush=True)
            if h==.00125 and levels==10:
                from matrix_pdvci import save_mode_archive
                for i,m in enumerate(modes):save_mode_archive(a.output/f'modal_{i}.npz',m)
            terms=[ProductTerm(1.,((i,'h1d_cm'),)) for i in range(3)]
            from matrix_pdvci.reduced_internal import reduced_potential_terms
            terms+=list(reduced_potential_terms(model,modes))
            from matrix_pdvci.reduced_internal import graded_product_terms
            for degree in range(3):
                metric=[np.zeros_like(v) for v in g];metric[degree]=g[degree]*CM/AMU
                for term in curvilinear_metric_terms(modes,CurvilinearMetricExpansion(*metric)):
                    terms+=list(graded_product_terms(term.coefficient,term.factors,modes,2-degree))
            operator=ProductOperator(modes,tuple(terms))
            properties=tuple(ProductOperator(modes,tuple(polynomial_terms(dip,component=c,modes=modes))) for c in range(3))
            states=product_states(modes,use_virtual_space=True,maximum_total_quanta=6,energy_cutoff_cm=6500.)
            targets=((0,0,0),(1,0,0),(0,1,0),(0,0,1))
            result=solve_reduced_pdvci(operator,states,targets,properties,maximum_selected=128,energy_tolerance_cm=.05)
            energies=result['energies_cm'];origin=energies-energies[0]
            from scipy.linalg import eigh
            full_h=operator.compiled_matrix(states,workers=2)
            full_e,full_u=eigh(full_h,subset_by_index=(0,3))
            full_mu=[full_u.conj().T@p.compiled_matrix(states,workers=2)@full_u for p in properties]
            full_origin=full_e-full_e[0]
            strengths=sum(abs(m[0])**2 for m in result['transition_matrices'])
            # Atomic-unit transition dipoles; standard integrated IR factor.
            from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
            intensity=IR_TRANSITION_FACTOR*origin*strengths
            row=dict(reduced_full_ci_origins_cm=full_origin.tolist(),selected_error_cm=float(np.max(abs(origin-full_origin))),reduced_full_ci_intensities_km_mol=(IR_TRANSITION_FACTOR*full_origin*sum(abs(m[0])**2 for m in full_mu)).tolist(),step=h,levels=levels,grid=grid,points=len(plan['points'])+len(wide),local_fit_points=len(plan['points']),fit=fit,angular_control_cm=max(abs(np.array(controls))),origins_cm=origin.tolist(),intensities_km_mol=intensity.tolist(),selected=result['selected_count'],candidates=len(states),solve_seconds=time.perf_counter()-t,acquisition_seconds=acqtime,fit_seconds=fittime,maximum_external_weight=float(np.max(result['external_weights'],initial=0)))
            if h==.00125 and levels==10:
                timings=[]
                for repeat in range(5):
                    tick=time.perf_counter()
                    solve_reduced_pdvci(operator,states,targets,properties,maximum_selected=128,energy_tolerance_cm=.05)
                    timings.append(time.perf_counter()-tick)
                np.savez(a.output/'reduced_operator.npz',hamiltonian=full_h,
                    properties=np.stack([p.compiled_matrix(states,workers=2) for p in properties]),
                    states=np.array(states),selected=result['selected_indices'],energies_cm=energies,
                    transition_matrices=np.stack(result['transition_matrices']))
                cuts=[]
                for quanta in (4,6,8):
                    domain=product_states(modes,use_virtual_space=True,maximum_total_quanta=quanta,energy_cutoff_cm=8500.)
                    matrix=operator.compiled_matrix(domain,workers=2)
                    ev,uv=eigh(matrix,subset_by_index=(0,3))
                    mu=[uv.conj().T@p.compiled_matrix(domain,workers=2)@uv for p in properties]
                    delta=ev-ev[0]
                    cuts.append(dict(maximum_total_quanta=quanta,products=len(domain),
                        origins_cm=delta.tolist(),intensities_km_mol=(IR_TRANSITION_FACTOR*delta*sum(abs(m[0])**2 for m in mu)).tolist()))
                row['virtual_space_control']=cuts
                row['solver_five_repetitions_seconds']=timings
                field_times=[]; gv_field_times=[]; gv_solve_times=[]
                for repeat in range(5):
                    tick=time.perf_counter()
                    obs=[value_gradient(q) for q in plan['points']]
                    ext=[value_gradient(q) for q in wide]
                    extdata=[dict(axis=2,points=wide,energies=[x[0] for x in ext],gradients=[x[1] for x in ext])]
                    fitted,_=fit_reduced_internal(catalog,plan,[x[0] for x in obs],[x[1] for x in obs],energy_reference=e0,source_sha256=source_hash,diagonal_extensions=extdata)
                    # Materialize only the sparse declared coupling words,
                    # not dense rank-three/rank-four native force tensors.
                    reduced_potential_terms(fitted,modes)
                    field_times.append(time.perf_counter()-tick)
                    tick=time.perf_counter()
                    [numpy_derivatives(pes,eq,k) for k in range(1,5)]
                    gv_field_times.append(time.perf_counter()-tick)
                    tick=time.perf_counter();solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='gdv');gv_solve_times.append(time.perf_counter()-tick)
                row['field_five_repetitions_seconds']=field_times
                row['gvpt2_field_five_repetitions_seconds']=gv_field_times
                row['gvpt2_solver_five_repetitions_seconds']=gv_solve_times
            cases.append(row);print('REDUCED',row,flush=True)
            (a.output/'progress.json').write_text(json.dumps(cases,indent=2)+'\n')
        (a.output/f'reduced_field_h{h}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    report=dict(host=host,source_sha256=source_hash,source_fortran_maximum_errors=np.max(errors,axis=0).tolist(),equilibrium=eq.tolist(),gvpt2=dict(fundamentals_cm=gv.fundamentals_cm.tolist(),states=gs.states,origins_cm=gs.transition_energies_cm.tolist(),intensities_km_mol=gs.ir_intensities_km_mol.tolist(),acquisition_seconds=full_acq,solve_seconds=gvtime),reduced=cases,cross=dict(frequencies_sorted_cm=[702.4,1046.9,1121.7],relative_intensities_sorted=[.047,1.,.039],intensities_from_literature=True),reference_sorted_cm=[700.9310,1042.0840,1103.1370],cost_scope='same published analytic PES; no electronic-structure speedup claim')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
