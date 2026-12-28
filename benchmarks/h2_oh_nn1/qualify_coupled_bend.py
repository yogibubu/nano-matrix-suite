"""Coupled regular bending DVR from the qualified analytic response only.

The reference plane is constructed in a regular nonredundant integration
chart from the physical IRC normal. No source evaluator or new PES point.
"""
from pathlib import Path
import argparse,json,sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import MASS,save,verified_host
import numpy as np
from matrix_dvr.stereographic_bend import FourAtomBendingChart
from matrix_dvr.full_metric import cartesian_internal_rotation_metric,KINETIC_CM_AMU_ANGSTROM2
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR


def setup(output,arc):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'owners'))
    from distance_angular_response import DistanceAngularResponse
    result=json.loads((output/'soft_sam_control/distance_response_qualification.json').read_text())
    if not result.get('SAM_response_fit_qualified',False):
        raise ValueError('the reserved-point angular/SAM fit qualification is required')
    folder=output/'soft_sam_control'/f's{arc:+.2f}'
    model=DistanceAngularResponse.from_dict(json.loads((folder/'distance_response_model.json').read_text()))
    ref=dict(np.load(output/'full_coordinate_audit'/f'cartesian_{arc:+.3f}.npz'))
    from matrix_smith import read_gic_definition_from_xyzin
    definition=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    chart=FourAtomBendingChart.from_smith_definition(definition);q0=chart.values(ref['xyz']);jet=chart.jet(q0)
    x=jet['coordinates_angstrom'];J=jet['tangents']
    # Independent value-only proper rotation; no SVD derivative is taken.
    a=ref['xyz']-np.average(ref['xyz'],axis=0,weights=MASS);b=x-np.average(x,axis=0,weights=MASS)
    U,s,Vh=np.linalg.svd((a*MASS[:,None]).T@b);R=U@np.diag([1,1,np.linalg.det(U@Vh)])@Vh
    if np.max(abs(a@R-b))>1e-9:raise ValueError('chart reconstruction changed reference geometry')
    full=cartesian_internal_rotation_metric(x,MASS,J,jet['second_derivatives'])
    G=full['kinetic_cm'][:6,:6]/KINETIC_CM_AMU_ANGSTROM2
    if arc==0:
        sf=dict(np.load(output/'saddle_field.npz'));index=int(np.argmin(sf['frequencies_cm']))
        normal=(sf['vectors'][:,index].reshape(4,3)@R).ravel()*np.repeat(np.sqrt(MASS),3)
    else:normal=(ref['gradient'].reshape(4,3)@R).ravel()
    c=J.reshape(12,6).T@normal;t=G@c;c/=np.sqrt(c@t);t=G@c
    if abs(c[:4]@t[:4])<1e-10:raise ValueError('reaction normal cannot be eliminated in passive coordinates')
    E=np.zeros((6,2));E[4:]=np.eye(2);E[:4]=-np.outer(t[:4],c[4:])/(c[:4]@t[:4])
    if max(abs(c@E))>1e-10:raise ValueError('bending plane leaves the IRC transverse section')
    return chart,model,q0,E,c


def run(output,arcs,widths,counts,levels=40,quadrature_offset=8):
    verified_host();root=output/'coupled_bend';root.mkdir(exist_ok=True);reports=[]
    for arc,L in zip(arcs,widths):
        chart,model,q0,E,c=setup(output,arc)
        folder=root/f's{arc:+.2f}';folder.mkdir(exist_ok=True)
        history=[]
        for n in counts:
            nq=2*n+quadrature_offset
            identity=hashlib.sha256((json.dumps(model.to_dict(),sort_keys=True)+repr((L,nq,q0.tolist(),E.tolist()))).encode()+Path(sys.modules[chart.__class__.__module__].__file__).read_bytes()+Path(sys.modules[cartesian_internal_rotation_metric.__module__].__file__).read_bytes()).hexdigest()
            cache=folder/f'grid_{identity}.npz'
            def fields(points):
                q=q0+(points-q0[4:])@E.T
                jet=chart.jet(q,transform=E)
                xs=jet['coordinates_angstrom'];D=jet['tangents'];DD=jet['second_derivatives']
                metric=[cartesian_internal_rotation_metric(x,MASS,j,k) for x,j,k in zip(xs,D,DD)]
                values=np.array([model.cartesian_jet(x)[0] for x in xs])
                return dict(kinetic_cm=np.array([m['kinetic_cm'][:2,:2] for m in metric]),
                    log_volume_gradient=np.array([m['log_volume_gradient'] for m in metric]),potential_cm=values,
                    minimum_potential_cm=float(min(values)),maximum_potential_cm=float(max(values)),
                    minimum_covariant_metric_eigenvalue=float(min(np.linalg.eigvalsh(m['covariant_metric']).min() for m in metric)))
            # The existing owner supplies identical quadrature nodes to all fields.
            nodes,w=np.polynomial.legendre.leggauss(nq);points=np.stack(np.meshgrid(L*nodes,L*nodes,indexing='ij'),axis=-1).reshape(-1,2)
            if cache.exists():data=dict(np.load(cache))
            else:data=fields(points);np.savez_compressed(cache,**data)
            print('grid',arc,L,n,'V range',data['minimum_potential_cm'],data['maximum_potential_cm'],flush=True)
            if data['minimum_potential_cm'] < -1000:
                save(folder/'status.json',dict(status='unphysical low extrapolated well; spectrum not accepted',arc=arc,width=L,source_evaluations=0))
                break
            op=CurvilinearSineDVR([[-L,L],[-L,L]],[n,n],[nq,nq],data['kinetic_cm'],data['log_volume_gradient'],data['potential_cm'])
            spectrum=op.solve(levels=min(levels,n*n-2),tolerance=1e-9)
            row=dict(basis_count=n,quadrature_count=nq,energies_cm=spectrum['energies_cm'],residuals_cm=spectrum['residuals_cm'])
            history.append(row);suffix='' if quadrature_offset==8 else f'_Q{nq}'
            np.savez_compressed(folder/f'spectrum_L{L:.3f}_N{n}{suffix}.npz',**spectrum)
            save(folder/f'convergence_L{L:.3f}.json',dict(arc_A_sqrt_amu=arc,width=L,reference_coordinates=q0,
                transverse_embedding=E,IRC_covector=c,chart=chart.to_dict(),history=history,
                source_evaluations=0,three_other_transverse_coordinates_frozen=True,molecular_rates_qualified=False))
            print('levels',arc,L,n,spectrum['energies_cm'][:6],flush=True)
        reports.append(dict(arc=arc,width=L,history=history))
    save(root/'status.json',dict(profiles=reports,source_evaluations=0,molecular_rates_qualified=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arcs',type=float,nargs='+',default=[0.,-1.]);p.add_argument('--widths',type=float,nargs='+',default=[.4,.8]);p.add_argument('--counts',type=int,nargs='+',default=[9,13,17])
    p.add_argument('--levels',type=int,default=40)
    p.add_argument('--quadrature-offset',type=int,default=8)
    a=p.parse_args()
    if len(a.arcs)!=len(a.widths):p.error('one width per reference required')
    if not a.counts or min(a.counts)<4 or a.levels<1 or a.quadrature_offset<0 or min(a.widths)<=0:
        p.error('positive widths/levels, basis sizes >=4 and nonnegative quadrature offset required')
    run(a.output,a.arcs,a.widths,a.counts,a.levels,a.quadrature_offset)
