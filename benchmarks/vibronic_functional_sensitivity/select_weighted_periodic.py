"""Refine a finite direct target field without consulting its control residuals."""
import argparse,json,hashlib,socket
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from matrix_architect.periodic_force_selection import select_periodic_force_fields,fourier_values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('observations',type=Path);p.add_argument('output',type=Path);p.add_argument('--state',default='S1')
    p.add_argument('--reference-deg',nargs='+',type=float,required=True);p.add_argument('--expected-host',required=True)
    a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    if a.output.exists():raise FileExistsError('Retain completed model selections')
    a.output.mkdir(parents=True)
    records=json.loads(a.observations.read_text())[a.state]
    train=[r for r in records if r['role']=='fit'];q=np.array([r['baseline']['phases'] for r in train]);reference=next(i for i,x in enumerate(q) if all(x==0))
    e=np.array([r['baseline']['energy']+r['delta']['energy'] for r in train]);e=(e-e[reference])*219474.6313705
    g=np.array([np.array(r['baseline']['gradient'])+r['delta']['gradient'] for r in train])*219474.6313705
    phase=np.deg2rad(a.reference_deg);axis=np.linspace(-np.pi/2,np.pi/2,25,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis])-phase
    candidates=[]
    for order in (2,3,4):
        waves=[(2*i,2*j) for i in range(order+1) for j in range(-order,order+1) if (i>0 or j>0) and abs(i)+abs(j)<=order]
        for even in (False,True):
            for weight in (.03,.1,.3,1.):
                for lam in (1e-8,1e-4,.01):
                    candidates.append(dict(wavevectors=waves,regularization=lam,derivative_weight_radian=weight,even_origin_radian=(-phase).tolist() if even else None))
    report,fields=select_periodic_force_fields(q,e,g,candidates,anchor_index=reference,shape_points=grid,minimum_energy=-50.,energy_scale=50.,gradient_scale=250.,retention_factor=1.25)
    report.update(host=socket.getfqdn(),new_electronic_jobs=0,source_sha256=hashlib.sha256(a.observations.read_bytes()).hexdigest(),controls_used_for_selection=False,fields={})
    dense=np.linspace(-np.pi/2,np.pi/2,61,endpoint=False);densegrid=np.array([(x,y) for x in dense for y in dense])-phase
    for index,field in fields.items():
        values=fourier_values(field,densegrid).reshape(len(dense),len(dense));mask=np.ones(values.shape,bool)
        for j in range(2):
            for step in (-1,1):mask &= values<=np.roll(values,step,j)
        minima=[]
        for start in densegrid[mask.ravel()]:
            opt=minimize(lambda x:field.derivatives(x)[0],start,jac=lambda x:field.derivatives(x)[1],method='BFGS',tol=1e-8)
            x=(opt.x+phase+np.pi/2)%np.pi-np.pi/2-phase;energy,gradient,hessian=field.derivatives(x)
            if all(np.linalg.norm((x-np.array(r['phases'])+np.pi/2)%np.pi-np.pi/2)>1e-4 for r in minima):minima.append(dict(phases=x.tolist(),energy_cm=energy,gradient_norm=float(np.linalg.norm(gradient)),curvatures=np.linalg.eigvalsh(hessian).tolist()))
        report['fields'][str(index)]=dict(surface_cm=field.to_dict(),minima=minima,dense_grid_minimum_cm=float(values.min()),shape_eligible=bool(len(minima)==2 and values.min()>=-50.00001))
    # Freeze all training-selected representations before computing control errors.
    (a.output/'training-frozen.json').write_text(json.dumps(report,indent=2)+'\n')
    for index,field in fields.items():
        controls=[]
        for r in records:
            if r['role']!='validation':continue
            x=r['baseline']['phases'];energy,gradient,_=field.derivatives(x)
            true=(r['baseline']['energy']+r['delta']['energy'])-(train[reference]['baseline']['energy']+train[reference]['delta']['energy'])
            controls.append(dict(phases=x,energy_error_cm=energy-true*219474.6313705,gradient_errors_cm_per_rad=(gradient-(np.array(r['baseline']['gradient'])+r['delta']['gradient'])*219474.6313705).tolist()))
        report['fields'][str(index)]['controls']=controls
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Selected',report['selected_index'],'retained',report['retained_indices'],flush=True)
    for index,record in report['fields'].items():print(index,record['shape_eligible'],record['minima'],record['controls'],flush=True)


if __name__=='__main__':main()
