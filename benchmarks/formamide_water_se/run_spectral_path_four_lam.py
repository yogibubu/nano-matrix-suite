"""Pruned Gaussian/Fourier four-LAM physical weak-metric calculation.

Compares a fixed set of transverse ZPE functions in one common active basis.
The transverse geometry remains the supplied path; no final SE is inferred.
"""
import argparse,json,hashlib,os,inspect
from dataclasses import replace
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('surface','chart','path','reference','zpe-directory','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--degree',type=int,default=3);p.add_argument('--quadrature',type=int,default=9);p.add_argument('--fourier',type=int,default=8)
    p.add_argument('--response-field',type=Path);p.add_argument('--field-tag',choices=('short','central','long'));a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from scipy.linalg import eigh
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    from matrix_dvr.periodic_kernel_field import PeriodicKernelField
    from matrix_dvr.weighted_angular_galerkin import pruned_gaussian_fourier_quadrature
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid
    from matrix_dvr.active_metric_galerkin import contract_active_metric_galerkin
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    from matrix_dvr.cartesian_response_path import CartesianResponsePath,dihedral_batch
    from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
    from matrix_gaussian import read_gaussian_fchk
    from matrix_chem.primitive_coordinates import dihedral
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'BO_contraction.npz').exists() or (out/'result.json').exists():
        raise FileExistsError('Existing spectral contractions are preserved; select a new output for a changed model')
    def save(name,data):(out/name).write_text(json.dumps(data,indent=2)+'\n')
    cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])));q0=np.array(cfg['reference_values']);active=np.array(cfg['active_indices']);mass=np.array(read_gaussian_fchk(a.reference).masses_amu);ref=tree.geometry(q0)
    nw=64;walls=np.array([1.1,1.1,.95]);basis=pruned_gaussian_fourier_quadrature(walls,[.25,.3,.2],a.degree,(a.quadrature,)*3,a.fourier,nw,fourier_representation='real')
    q=basis['points'];labels=basis['occupations'];np.arange(len(q))%nw;theta=basis['points'][:nw,-1]
    z=np.load(a.path);path=TerminalAnglePath.from_samples(tree,q0,active,z['phi_rad'],z['coordinates_A'])
    if a.response_field is not None:
        qualification=a.response_field.parent/'result.json'
        report=json.loads(qualification.read_text()) if qualification.exists() else {}
        eligible=[m for m in report.get('models',[]) if m.get('tag')==a.response_field.stem and m.get('qualified_for_propagation')
            and m.get('coordinate_representation')=='Cartesian' and m.get('artifact_sha256')==hashlib.sha256(a.response_field.read_bytes()).hexdigest()]
        if len(eligible)!=1:raise ValueError('A qualified Cartesian response with matching source hash is required before propagation')
        path=CartesianResponsePath(path,PeriodicShepardHermiteField.from_dict(json.loads(a.response_field.read_text())))
        cache=out/'embedding_chunks';cache.mkdir(exist_ok=True);parts=[]
        provenance=dict(response_sha256=hashlib.sha256(a.response_field.read_bytes()).hexdigest(),basis_degree=a.degree,quadrature=a.quadrature,fourier=a.fourier)
        provenance['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (a.chart,a.path,Path(inspect.getsourcefile(TerminalAnglePath)),Path(inspect.getsourcefile(CartesianResponsePath)),Path(inspect.getsourcefile(PeriodicShepardHermiteField)))}
        request=cache/'request.json'
        if request.exists() and json.loads(request.read_text())!=provenance:raise ValueError('Cached response embedding request changed')
        request.write_text(json.dumps(provenance,indent=2)+'\n')
        for start in range(0,len(q),2048):
            stop=min(start+2048,len(q));f=cache/(str(start)+'.npz')
            if f.exists():
                stored=np.load(f)
                if not np.array_equal(stored['points'],q[start:stop]):raise ValueError('Cached geometric points changed')
                part={key:stored[key] for key in ('geometry_A','tangents')}
            else:
                part=path.evaluate(q[start:stop]);np.savez_compressed(f,points=q[start:stop],**part)
            parts.append(part);save('status.json',dict(stage='building_mean_response_embedding',completed=stop,nodes=len(q),new_QM=0))
        embedded={key:np.concatenate([v[key] for v in parts]) for key in ('geometry_A','tangents')}
    else:embedded=path.evaluate(q)
    geometry=embedded['geometry_A'];D=embedded['tangents']
    path.evaluate(np.column_stack([np.zeros((nw,3)),theta]))['geometry_A']
    audit_ids=np.linspace(0,len(q)-1,min(128,len(q)),dtype=int)
    realized=np.array([tree.values(geometry[i])[active[:3]] for i in audit_ids])
    mismatch=float(abs(np.angle(np.exp(1j*(realized-q0[active[:3]]-q[audit_ids,:3])))).max())
    save('geometry_coordinate_audit.json',dict(maximum_nominal_terminal_angle_difference_radian=mismatch,nodes_checked=len(audit_ids),
        embedding_owner='CartesianResponsePath' if a.response_field else 'TerminalAnglePath',potential_coordinates='Actual realized geometry' if a.response_field else 'Exact terminal offsets'))
    if a.response_field is None and mismatch>1e-8:raise ValueError('Rotational geometry does not realize the declared PES coordinates')
    physical=np.column_stack([np.angle(np.exp(1j*(dihedral_batch(geometry,tree.primitives[i].atoms)-q0[i]))) for i in active])
    water=tree.primitives[active[3]];other=list(water.atoms);other[-1]=tree.order[-1]
    phi0=dihedral(*water.atoms,ref)+dihedral(*other,ref)
    zq=physical.copy();zq[:,3]=dihedral_batch(geometry,water.atoms)+dihedral_batch(geometry,other)-phi0
    # One fixed proper body rotation changes no internal metric or physical level.
    centered=ref-np.average(ref,axis=0,weights=mass);inertia=np.eye(3)*np.einsum('i,ia,ia->',mass,centered,centered)-np.einsum('i,ia,ib->ab',mass,centered,centered);_,axes=np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:axes[:,-1]*=-1
    geometry=geometry@axes;D=np.einsum('pias,ab->pibs',D,axes)
    save('status.json',dict(stage='building_spectral_metric',nodes=len(q),basis=len(labels),new_QM=0))
    metric=cartesian_internal_rotation_metric_grid(geometry,mass,D);G=metric['kinetic_cm'];rho=np.sqrt(np.linalg.det(metric['covariant_metric']));rho/=rho[len(rho)//2]
    model=periodic_surface_from_dict(json.loads(a.surface.read_text()));V=np.concatenate([model.evaluate(physical[i:i+256],allow_extrapolation=True) for i in range(0,len(q),256)]).reshape(-1,nw);V=.5*(V+np.roll(V,nw//2,axis=-1));V=V.ravel()
    sectors=np.mod(labels[:,-1],2);save('status.json',dict(stage='contracting_spectral_kinetic_and_rotation',nodes=len(q),basis=len(labels),new_QM=0))
    base=contract_active_metric_galerkin(basis['values'],basis['momenta'],G,V,volume_density=rho,sectors=sectors)
    np.savez_compressed(out/'BO_contraction.npz',hamiltonian_cm=base.hamiltonian_cm,linear_cm=base.linear_cm,quadratic_cm=base.quadratic_cm,transform=base.transform,sectors=sectors)
    u=(basis['values']*np.sqrt(rho)[:,None])@base.transform;rows=[]
    for name in ('short','central','long'):
        if a.field_tag and a.field_tag!=name:continue
        field=PeriodicKernelField.from_dict(json.loads((a.zpe_directory/(name+'.json')).read_text()));delta=field.evaluate(zq);delta=delta.reshape(-1,nw);delta=.5*(delta+np.roll(delta,nw//2,axis=-1));delta=delta.ravel();current=replace(base,hamiltonian_cm=base.hamiltonian_cm+u.T.conj()@(delta[:,None]*u));save('status.json',dict(stage='diagonalizing_spectral_VAD',field=name,new_QM=0))
        report=current.lowest_sector_branches(retained_per_sector=16);controls=current.lowest_sector_branches(retained_per_sector=24);ev,vec=eigh(current.hamiltonian_cm,subset_by_index=(0,1));prob=abs(u@vec[:,0])**2;prob/=sum(prob)
        row=dict(tag=name,**controls,full_resolvent=current.isolated_band_rotational_tensors(),retained16=report,basis_degree=a.degree,quadrature=a.quadrature,fourier=a.fourier,basis_size=len(labels),ground_outer15percent_probability=[float(sum(prob[abs(q[:,i])>.85*walls[i]])) for i in range(3)],ground_probability_outside_electronic_source_box=float(sum(prob[np.any(abs(q[:,:3])>np.array([.87267,.7854,.69814]),axis=1)])),adiabatic_minimum_sampled_cm=float(min(V+delta)),new_QM=0,final_DeltaVib_ready=False)
        save(name+'_result.json',row);np.savez_compressed(out/(name+'_contraction.npz'),hamiltonian_cm=current.hamiltonian_cm);rows.append(row);print(json.dumps(row),flush=True)
    hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in [('surface',a.surface),('chart',a.chart),('path',a.path),('reference',a.reference),('driver',Path(__file__))]}
    if a.response_field:hashes['response_field']=hashlib.sha256(a.response_field.read_bytes()).hexdigest()
    save('result.json',dict(new_QM=0,physical_walls_radian=walls.tolist(),orthogonality_error=base.orthogonality_error,source_sha256=hashes,results=rows,scope='Four active LAMs plus interpolated collective transverse harmonic ZPE; Cartesian mean response when explicitly supplied; no final VPT2 subtraction or SE fit'))
    save('status.json',dict(stage='spectral_VAD_complete',new_QM=0))


if __name__=='__main__':main()
