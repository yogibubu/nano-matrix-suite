"""Native four-LAM LOCK pilot on a declared prescribed transverse path.

Three independent terminal-H dihedrals and one periodic exchange angle are
quantized together. The remaining internal geometry follows the supplied path;
this pilot contains neither the 17-mode transverse ZPE nor a final DeltaVib.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('surface','chart','path','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--hydrogen-grid',type=int,default=7)
    p.add_argument('--water-grid',type=int,default=64)
    p.add_argument('--states',type=int,default=24)
    p.add_argument('--transverse-zpe',type=Path)
    p.add_argument('--hydrogen-walls',type=float,nargs=3,help='Fixed physical Dirichlet half widths; use interior grid nodes')
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified remote compute host required')
    from scipy.signal import resample
    from matrix_gaussian import read_gaussian_fchk
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid
    from matrix_dvr.lam_metric import lam_rotation_surface_from_metric_tensors
    from matrix_rovib.lam_rotation import solve_lam_rotation,write_lam_rotation_surface
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    def save(name,data):
        (out/name).write_text(json.dumps(data,indent=2)+'\n')
    cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    active=np.array(cfg['active_indices']);q0=np.array(cfg['reference_values'])
    model=periodic_surface_from_dict(json.loads(a.surface.read_text()))
    if len(active)!=4:raise ValueError('Four active dihedrals required')
    mass=np.array(read_gaussian_fchk(a.reference).masses_amu)
    z=np.load(a.path);oldphi=z['phi_rad'];oldx=z['coordinates_A']
    if abs(oldphi[-1]-oldphi[0]-2*np.pi)>1e-10:raise ValueError('Closed periodic path required')
    n=a.water_grid;nh=a.hydrogen_grid
    if n%2 or n<32 or nh<5 or nh%2!=1:raise ValueError('Resolved even water and odd hydrogen grids required')
    phi=oldphi[0]+np.arange(n)*2*np.pi/n
    # Reconstruct each geometry in the same physical integration frame.
    x=resample(np.array([tree.geometry(tree.values(xx)) for xx in oldx[:-1]]),n,axis=0)
    frequencies=np.fft.fftfreq(n,d=1/n)
    dx=np.fft.ifft(1j*frequencies[:,None,None]*np.fft.fft(x,axis=0),axis=0).real
    value=tree.values(x[0]);value[active[:3]]=q0[active[:3]];ref=tree.geometry(value)
    jet=tree.cartesian_jet(ref);first=jet['tangent'][:,active[:3]].reshape(len(mass),3,3)
    atoms=[];centers=[];radials=[];slopes=[]
    for k,index in enumerate(active[:3]):
        primitive=tree.primitives[index]
        if primitive.kind!='dihedral':raise ValueError('Independent terminal dihedrals required')
        _,b,c,h=primitive.atoms;axis=ref[b]-ref[c];axis/=np.linalg.norm(axis)
        center=ref[c]+axis*np.dot(ref[h]-ref[c],axis);radial=ref[h]-center;d=first[h,:,k]
        if np.max(abs(np.delete(first[:,:,k],h,axis=0)))>1e-9:raise ValueError('Selected H is not terminal in the integration tree')
        if abs(d@radial)>1e-9 or abs(d@d-radial@radial)>1e-9:raise ValueError('Dihedral tangent does not represent the terminal rotation')
        atoms.append(h);centers.append(center);radials.append(radial);slopes.append(d)
    limits=np.asarray(model.sampled_extent_radian[:3]);bounds=np.minimum(limits,np.array([.88,.79,.70]))
    if a.hydrogen_walls is not None:
        bounds=np.array(a.hydrogen_walls,float)
        if np.any(bounds<=0):raise ValueError('Positive physical hydrogen walls required')
    axes=[np.linspace(-L,L,nh+2)[1:-1] if a.hydrogen_walls is not None else np.linspace(-L,L,nh) for L in bounds]
    grids=(phi,*axes);shape=(n,nh,nh,nh)
    points=np.stack(np.meshgrid(*grids,indexing='ij'),axis=-1).reshape(-1,4)
    indices=np.repeat(np.arange(n),nh**3);geometry=x[indices].copy();D=np.zeros((len(points),len(mass),3,4));D[:,:,:,0]=dx[indices]
    for k,h in enumerate(atoms):
        angle=points[:,k+1];co=np.cos(angle)[:,None];si=np.sin(angle)[:,None]
        geometry[:,h]=centers[k]+co*radials[k]+si*slopes[k]
        D[:,h,:,0]=0.;D[:,h,:,k+1]=-si*radials[k]+co*slopes[k]
    water_q=np.angle(np.exp(1j*(np.array([tree.values(xx)[active[3]] for xx in x])-q0[active[3]])))
    q=np.column_stack([points[:,1:],water_q[indices]])
    raw=np.concatenate([model.evaluate(q[i:i+256],allow_extrapolation=True) for i in range(0,len(q),256)]).reshape(shape)
    transverse_audit=None
    if a.transverse_zpe is not None:
        from matrix_dvr.periodic_kernel_field import PeriodicKernelField
        from matrix_chem.primitive_coordinates import dihedral
        zpe=PeriodicKernelField.from_dict(json.loads(a.transverse_zpe.read_text()))
        water=tree.primitives[active[3]];partner=list(water.atoms);partner[-1]=tree.order[-1]
        origin=tree.geometry(q0);phi0=.5*(dihedral(*water.atoms,origin)+dihedral(*partner,origin))
        collective=np.array([.5*(dihedral(*water.atoms,xx)+dihedral(*partner,xx))-phi0 for xx in x])
        zq=q.copy();zq[:,3]=2*collective[indices]
        delta=zpe.evaluate(zq).reshape(shape)
        transverse_audit=dict(model_sha256=hashlib.sha256(a.transverse_zpe.read_bytes()).hexdigest(),relative_ZPE_min_cm=float(delta.min()),relative_ZPE_max_cm=float(delta.max()),exchange_error_cm=float(abs(delta-np.roll(delta,n//2,axis=0)).max()))
        raw+=delta
    potential=.5*(raw+np.roll(raw,n//2,axis=0));potential-=potential.min()
    save('status.json',dict(stage='building_four_LAM_metric',nodes=len(points),new_QM=0))
    metric=cartesian_internal_rotation_metric_grid(geometry,mass,D)['covariant_metric'].reshape(shape+(7,7))
    surface=lam_rotation_surface_from_metric_tensors(grids,potential*29979.2458,
        metric[...,4:,4:],metric[...,4:,:4],metric[...,:4,:4],periodic=(True,False,False,False),
        labels=('water_exchange','Hsyn_oop','Hanti_oop','HCO_oop'),lam_symmetry_orders=(2,1,1,1),
        include_geometric_potential=True,metadata=dict(diagnostic_only=True,new_QM=0,
            scope='Four LAMs on archived transverse geometry, optional collective harmonic transverse ZPE; no final rotational DeltaVib subtraction'))
    write_lam_rotation_surface(out/'surface.npz',surface)
    save('request.json',dict(new_QM=0,diagnostic_only=True,grid=list(shape),hydrogen_bounds_radian=bounds.tolist(),
        independent_H_atom_indices=atoms,fixed_Dirichlet_walls=a.hydrogen_walls,transverse_ZPE=transverse_audit,source_sha256={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in [('surface',a.surface),('chart',a.chart),('path',a.path),('reference',a.reference),('driver',Path(__file__))]},
        transverse_geometry='prescribed archived path; no new relaxed-response fit',
        potential_projection_max_change_cm=float(abs(potential+(.5*(raw+np.roll(raw,n//2,axis=0))).min()-raw).max())))
    save('status.json',dict(stage='solving_four_LAM_LOCK',nodes=len(points),retained_states=a.states,new_QM=0))
    result=solve_lam_rotation(surface,j_values=range(6),lam_state_count=a.states,primitive_basis='fourier',workers=1)
    selected={}
    for J,block in result.blocks.items():
        for sector in (0,1):
            candidates=[l for l in block.levels if l.symmetry_sector==sector]
            if not candidates:raise ValueError('Missing exchange-sector branch')
            selected[J,sector]=min(candidates,key=lambda l:l.energy_MHz)
    transitions=[]
    for J in range(1,6):
        nu=[selected[J,s].energy_MHz-selected[J-1,s].energy_MHz for s in (0,1)]
        transitions.append(dict(J_upper=J,even_minus_odd_MHz=nu[0]-nu[1],
            minimum_parent_purity=min(selected[J,s].parent_purity for s in (0,1))))
    prob=abs(result.basis.vectors[:,0].reshape(shape))**2;prob/=prob.sum()
    row=dict(new_QM=0,diagnostic_only=True,final_DeltaVib_ready=False,
        branch_selection='Lowest energy at each J and exchange sector; native Ka/Kc labels do not select states',
        zero_J_gap_cm=(selected[0,1].energy_MHz-selected[0,0].energy_MHz)/29979.2458,
        transitions=transitions,ground_outer_grid_layer_probability=[float(np.take(prob,[0,-1],axis=i).sum()) for i in (1,2,3)],
        hermiticity_error_MHz=result.hermiticity_error_MHz)
    save('result.json',row);np.savez_compressed(out/'states.npz',energies_MHz=result.basis.energies_MHz,vectors=result.basis.vectors,symmetry_sectors=result.basis.symmetry_sectors)
    save('status.json',dict(stage='four_LAM_pilot_complete',new_QM=0));print(json.dumps(row),flush=True)


if __name__=='__main__':main()
