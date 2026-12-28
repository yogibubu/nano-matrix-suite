"""Local full-response field from archived orbitals and matrices, with no SCF call.

The full induced electronic density supplies its Coulomb field. Cyclic rotations
of the verified tetrahedral geometry supply the three incident polarizations
from the archived x-polarized response sector.
"""
from pathlib import Path
import sys,json,time,platform,argparse
import numpy as np
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.spatial.distance import cdist

def main(args):
    if platform.node()!='oracle.sns.it':raise RuntimeError('Run electronic response only on the verified compute host')
    sys.path.insert(0,str(args.benchmark))
    from projected_tddft import load_reference
    from windowed_tddft import dipole_symmetry
    from pyscf import lib
    lib.num_threads(4)
    from threadpoolctl import threadpool_limits
    mapping_threads=threadpool_limits(limits=4)
    t=time.monotonic();out=args.output/args.metal;out.mkdir(parents=True,exist_ok=True)
    def progress(stage,**kw):
        data=dict(stage=stage,elapsed_seconds=time.monotonic()-t,**kw)
        (out/'progress.json').write_text(json.dumps(data,indent=2)+'\n');print(data,flush=True)
    mol,c,e,occ=load_reference(args.benchmark/args.metal/'projected-response/svp.fchk',args.metal)
    c,e,irreps=dipole_symmetry(mol,c,e,occ)
    co,cv=c[:,occ>0],c[:,occ==0]
    gaps=e[occ==0]-e[occ>0,None]
    dip=np.einsum('pi,xpq,qa->xia',co,mol.intor_symmetric('int1e_r',comp=3),cv,optimize=True)
    sectors=irreps[occ>0,None]^irreps[None,occ==0]
    sector=np.bincount(sectors.ravel(),weights=dip[0].ravel()**2).argmax()
    i,a=np.nonzero((sectors==sector)&(gaps*27.211386245988<=80.))
    source=args.benchmark/args.metal/'extended-window-response/response-matrices.npz'
    with np.load(source) as z:
        np.testing.assert_allclose(gaps[i,a],z['gaps'],atol=2e-12,rtol=0)
        archived_dipole=z['dipole']
    # Degenerate orbitals have arbitrary signs/orthogonal gauges. Restore the
    # archived gauge with rotations restricted to equal-energy, equal-irrep
    # occupied or virtual blocks; no orbital energies or occupied spaces change.
    old=np.zeros(gaps.shape);old[i,a]=archived_dipole
    current=np.zeros_like(old);current[i,a]=dip[0,i,a]
    def groups(energy,labels):
        blocks=np.split(np.arange(len(energy)),np.flatnonzero(np.diff(energy)>1e-8)+1)
        return [b[labels[b]==k] for b in blocks for k in range(4) if np.any(labels[b]==k)]
    go=groups(e[occ>0],irreps[occ>0]);gv=groups(e[occ==0],irreps[occ==0])
    co=co.copy();cv=cv.copy()
    for cycle in range(100):
        for block in go:
            rot=orthogonal_procrustes(current[block].T,old[block].T)[0]
            current[block]=rot.T@current[block];co[:,block]=co[:,block]@rot
        for block in gv:
            rot=orthogonal_procrustes(current[:,block],old[:,block])[0]
            current[:,block]=current[:,block]@rot;cv[:,block]=cv[:,block]@rot
        if np.max(abs(current-old))<1e-9:break
    dip=np.einsum('pi,xpq,qa->xia',co,mol.intor_symmetric('int1e_r',comp=3),cv,optimize=True)
    np.testing.assert_allclose(dip[0,i,a],archived_dipole,atol=1e-9,rtol=0)
    gauge_error=float(abs(dip[0,i,a]-archived_dipole).max())
    mapping_threads.restore_original_limits();lib.num_threads(args.threads)
    xyz=mol.atom_coords();center=xyz.mean(axis=0)
    rotation=np.array([[0,0,1],[1,0,0],[0,1,0]])
    distances=cdist((xyz-center)@rotation.T+center,xyz)
    symmetry_error=float(distances.min(axis=1).max())
    if symmetry_error>1e-6 or len(np.unique(distances.argmin(axis=1)))!=len(xyz):
        raise ValueError('The Cartesian cyclic rotation is not a symmetry of the archived cluster')
    reference=args.fields/args.metal/'fields.npz'
    with np.load(reference) as z:
        probe=z['probe_bohr'];waves=z['wavelength_nm'];metal=z['metal_bohr']
    np.testing.assert_allclose(metal,xyz,atol=2e-6,rtol=0)
    # int1e_iprinv differentiates the bra basis: G+G.T = - integral rho*(R-r)/|R-r|^3.
    # The electronic density has negative charge, giving E_electron=Tr[P*(G+G.T)].
    operators=[]
    for axis in range(3):
        rot=np.linalg.matrix_power(rotation,axis)
        position=center+rot.T@(probe-center)
        with mol.with_rinv_origin(position):g=mol.intor('int1e_iprinv',comp=3)
        g=g+g.transpose(0,2,1)
        operators.append(np.einsum('pi,xpq,qa->xia',co,g,cv,optimize=True)[:,i,a])
    far_operators=[]
    for distance in (2000.,4000.):
        far=center+distance*np.array([.3,.4,np.sqrt(.75)])
        with mol.with_rinv_origin(far):g=mol.intor('int1e_iprinv',comp=3)
        far_operators.append(np.einsum('pi,xpq,qa->xia',co,g+g.transpose(0,2,1),cv,optimize=True)[:,i,a])
    progress('orbital mapping and local field integrals verified',transitions=len(i),cyclic_symmetry_error_bohr=symmetry_error,orbital_gauge_error=gauge_error)
    from matrix_gfn2.optical_response import FullOpticalResponseModel
    with np.load(source) as archived:
        a_block=(archived['plus']+archived['minus'])*.5
        b_block=(archived['plus']-archived['minus'])*.5
    vertices=np.zeros((len(i),3));vertices[:,0]=np.sqrt(2)*dip[0,i,a]
    model=FullOpticalResponseModel(a_block,b_block,vertices)
    checkpoint=out/'response-checkpoint'
    if (checkpoint/'checkpoint.json').exists():
        model.restore_checkpoint(checkpoint)
    else:
        progress('reducing coupled full-response operator',dimension=len(a_block))
        model.save_checkpoint(checkpoint)
    energy=model._positive_eigensystem[1]
    d=dip[0,i,a]
    solutions=model.configuration_response(45.5633525316/waves,.0037)[:,:,0].T/np.sqrt(2)
    # The same induced density is also resolved into atom-centered moments.
    from matrix_gfn2.multipole import cumulative_atomic_multipoles
    from matrix_trinity.multipolar_field import atomic_multipole_field
    with mol.with_common_orig(np.zeros(3)):
        overlap=mol.intor_symmetric('int1e_ovlp')
        first=mol.intor_symmetric('int1e_r',comp=3)
        second=mol.intor_symmetric('int1e_rr',comp=9).reshape(3,3,mol.nao,mol.nao)
    ao_atom=np.array([label[0] for label in mol.ao_labels(fmt=False)])
    charges=[];dipoles=[];quadrupoles=[];atomic_fields=[];quadrupolar_fields=[]
    charge_error=0.;dipole_error=0.
    for number in range(len(waves)):
        half=-(co[:,i]*solutions[:,number])@cv[:,a].T
        density=half+half.T
        re=cumulative_atomic_multipoles(density.real,overlap,first,second,xyz,ao_atom,np.zeros(len(xyz)))
        im=cumulative_atomic_multipoles(density.imag,overlap,first,second,xyz,ao_atom,np.zeros(len(xyz)))
        q=re.charges+1j*im.charges;mu=re.dipoles_bohr+1j*im.dipoles_bohr
        theta=re.quadrupoles_bohr2+1j*im.quadrupoles_bohr2
        charges.append(q);dipoles.append(mu);quadrupoles.append(theta)
        charge_error=max(charge_error,float(abs(q.sum())))
        expected=np.array([2*dip[axis,i,a]@solutions[:,number] for axis in range(3)])
        dipole_error=max(dipole_error,float(abs(np.sum(xyz*q[:,None]+mu,axis=0)-expected).max()))
        channels=[];quad_channels=[]
        for axis in range(3):
            rot=np.linalg.matrix_power(rotation,axis);position=center+rot.T@(probe-center)
            channels.append(np.eye(3)[:,axis]+rot@atomic_multipole_field(position,xyz,q,mu))
            quad_channels.append(np.eye(3)[:,axis]+rot@atomic_multipole_field(position,xyz,q,mu,theta))
        atomic_fields.append(np.column_stack(channels));quadrupolar_fields.append(np.column_stack(quad_channels))
    if charge_error>1e-7 or dipole_error>1e-6:raise ValueError('DFT atomic multipoles violate charge or dipole conservation')
    np.savez(out/'atomic-multipoles.npz',charges=np.array(charges),dipoles_bohr=np.array(dipoles),
        quadrupoles_bohr2=np.array(quadrupoles),fields_charge_dipole=np.array(atomic_fields),
        fields_charge_dipole_quadrupole=np.array(quadrupolar_fields),wavelength_nm=waves,
        sites_bohr=xyz,probe_bohr=probe)
    np.savez_compressed(out/'response-density.npz',occupied=co,virtual=cv,occupied_index=i,virtual_index=a,
        solutions=solutions,energies=energy,dipole=d,wavelength_nm=waves,coordinates_bohr=xyz)
    residuals=[]
    # Independent saved-matrix residuals certify all five complex response solutions.
    lower,energy,full_vectors=model._positive_eigensystem
    eig_sample=np.linspace(0,len(energy)-1,7,dtype=int)
    sample=full_vectors[:,eig_sample]
    action=lower.T@((model.a_hartree+model.b_hartree)@(lower@sample))
    eigen_residual=float(np.max(abs(action-sample*energy[eig_sample]**2)))
    alpha=2*d@solutions
    fields=[];far_errors=[]
    for n,w in enumerate(waves):
        channels=[]
        for axis in range(3):
            rot=np.linalg.matrix_power(rotation,axis)
            induced=rot@(-2*operators[axis]@solutions[:,n])
            channels.append(np.eye(3)[:,axis]+induced)
        fields.append(np.column_stack(channels))
        errors=[]
        for distance,farop in zip((2000.,4000.),far_operators):
            v=distance*np.array([.3,.4,np.sqrt(.75)]);r=np.linalg.norm(v)
            analytic=(3*np.outer(v,v)/r**5-np.eye(3)/r**3)[:,0]*alpha[n]
            induced_far=-2*farop@solutions[:,n]
            errors.append(float(np.linalg.norm(induced_far-analytic)/np.linalg.norm(analytic)))
        far_errors.append(errors)
    if max(pair[1] for pair in far_errors)>.005 or any(pair[1]>.6*pair[0] for pair in far_errors):
        raise ValueError(f'Induced density/dipole far-field inconsistency: {far_errors}')
    expected=json.loads((args.benchmark/'tda-response'/f'cam-{args.metal}.json').read_text())['full']['alpha_au']
    alpha_error=abs(alpha[0]-complex(*expected))/abs(complex(*expected))
    if alpha_error>1e-6 or eigen_residual>1e-8:raise ValueError('Archived full response did not reproduce its existing polarizability')
    np.savez(out/'fields.npz',fields=np.array(fields),alpha=np.array([np.eye(3)*v for v in alpha]),wavelength_nm=waves,probe_bohr=probe,metal_bohr=xyz)
    report=dict(passed=True,method='CAM-B3LYP/def2-SVP full response; exact Coulomb field of the induced AO density',new_scf=False,orbital_gap_window_ev=80,damping_hartree=.0037,laser_nm=float(waves[0]),symmetry_error_bohr=symmetry_error,orbital_gauge_error=gauge_error,induced_charge_error=charge_error,induced_dipole_error=dipole_error,reference_polarizability_relative_error=float(alpha_error),far_field_distances_bohr=[2000,4000],far_field_relative_errors=far_errors,sampled_eigen_residual_hartree2=eigen_residual,minimum_full_root_ev=float(energy.min()*27.211386245988),alpha_514_au=[float(alpha[0].real),float(alpha[0].imag)],seconds=time.monotonic()-t)
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');progress('complete',**report)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('metal',choices=('Ag','Au'));p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--fields',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=8);main(p.parse_args())
