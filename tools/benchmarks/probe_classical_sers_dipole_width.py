"""One-parameter dipole-width control using saved DFT and TRINITY responses.

Reuse audit: dynamic response and reciprocal multipoles belong to
matrix_trinity.omega_quadrupoles; Raman contractions to matrix_trinity.sers.
The static diagnostic assembles the same existing Gaussian Coulomb blocks
used by tools/local_field/cappelli_quadrupoles.py and solves the neutral
constrained linear system with scipy.linalg. No electronic calculation.
"""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
import yaml
from scipy.linalg import eigvalsh,solve
from matrix_trinity.omega_quadrupoles import QuadrupolarInteraction,omega_fqfmu_quadrupole_fields
from matrix_trinity.omega_fqfmu import published_material,_gaussian_pairs
from matrix_trinity.sers import sers_stokes_lines
from refit_classical_sers_tau_area import write,HARTREE_EV,HARTREE_NM


def static_response(xyz,material,beta):
    n=len(xyz);interaction=QuadrupolarInteraction(xyz,material,beta)
    q,mu,qq=[np.vstack([b[k] for b in interaction.cached]) for k in (2,3,4)]
    potential,_,_=_gaussian_pairs(xyz,xyz,np.sqrt(2)*material['charge_width'],1)
    np.fill_diagonal(potential,material['hardness'])
    _,mixed,_=_gaussian_pairs(xyz,xyz,np.hypot(material['charge_width'],material['dipole_width']),2)
    _,_,dip=_gaussian_pairs(xyz,xyz,np.sqrt(2)*material['dipole_width'],4)
    dip[np.arange(n),np.arange(n)]=0
    qm=-mixed.reshape(n,3*n);mm=-dip.transpose(0,2,1,3).reshape(3*n,3*n)
    # Keep the published Ag local static dipole susceptibility fixed, independently
    # of the scanned Gaussian interaction width.
    matrix=np.block([[potential,qm,q],[qm.T,mm+np.eye(3*n)/49.9843,mu],[q.T,mu.T,qq+np.eye(5*n)/beta]])
    minimum=float(eigvalsh(matrix,subset_by_index=(0,0))[0])
    c=np.r_[np.ones(n),np.zeros(8*n)];x=xyz-xyz.mean(axis=0)
    rhs=np.vstack([x,np.tile(np.eye(3),(n,1)),np.zeros((5*n+1,3))])
    augmented=np.block([[matrix,c[:,None]],[c[None,:],np.zeros((1,1))]])
    solution=solve(augmented,rhs,assume_a='sym')
    np.testing.assert_allclose(augmented@solution,rhs,rtol=1e-8,atol=1e-9)
    alpha=x.T@solution[:n]+solution[n:4*n].reshape(n,3,3).sum(axis=0)
    np.testing.assert_allclose(alpha,alpha.T,atol=1e-8)
    return float(np.trace(alpha)/3),minimum


def main(root,publication,out):
    if platform.node()!='oracle.sns.it':raise RuntimeError('Use the verified compute host')
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    material=published_material('Ag')
    with np.load(publication/'pyridine/Ag/fields.npz') as z:xyz=z['metal_bohr'];probe=z['probe_bohr'];waves=z['wavelength_nm']
    with np.load(root/'Ag/refit/observations.npz') as z:
        fields_ref=z['target_fields'][:,0];tensors=z['raman_tensors'];normal=z['normal'];free=z['free_areas'];de=z['dft_energy'];ds=z['dft_strength']
    with np.load(root/'Ag/atomic-quadrupole.npz') as z:qe=z['energy_hartree'];qv=z['quadrupole_vertices'];beta0=float(z['beta_static'].real)
    raw=yaml.safe_load((root/'optical_constants/Ag-Johnson.yml').read_text())
    constants=np.array([[float(v) for v in line.split()] for line in raw['DATA'][0]['data'].splitlines() if line.strip()]);constants[:,0]*=1000
    static_target=float(np.sum(2*ds/de));shifts=1e7/waves[0]-1e7/waves[1:]
    def bands(fields):
        area=sers_stokes_lines(shifts,tensors,laser_nm=float(waves[0]),excitation=fields[0]@normal,reciprocal=np.einsum('wij,j->wi',fields[1:],normal),temperature_k=298.).complex_tensor
        return area/free,100*area/area[0]
    ef_ref,ratio_ref=bands(fields_ref)
    plan=dict(parameter='Ag Gaussian dipole width',original=material,static_dipole_susceptibility_bohr3=49.9843,static_target=static_target,
        frozen=['tau','area','all other material parameters','atomic quadrupoles','DFT poles','geometry','Raman tensors','optical constants'],
        constraints='No worsening of static polarizability, two global spectral errors, complex alpha at 514.5 nm, integrated strength, and absorptive minimum; positive static energy and laser/Stokes passivity',
        factors=np.linspace(.7,1.3,25).tolist())
    write(out/'definition.json',plan)
    def evaluate(factor,points):
        path=out/f'f{factor:.9f}-n{points}.json'
        if path.exists():return json.loads(path.read_text())
        candidate=dict(material,dipole_width=material['dipole_width']*factor)
        sta,minimum=static_response(xyz,candidate,beta0)
        grid=np.linspace(1.,6.,points);wave=np.r_[HARTREE_NM*HARTREE_EV/grid,waves];z=HARTREE_NM/wave+1j*.0037
        beta=(1/(qe[None,:]-z[:,None])+1/(qe[None,:]+z[:,None]))@np.mean(qv*qv,axis=0)
        response=omega_fqfmu_quadrupole_fields(wave,atoms_bohr=xyz,probe_bohr=probe,material=candidate,optical_constants=constants,quadrupole_polarizability=beta,quadrupole_static=beta0,return_response=True)
        alpha=np.trace(response.total_dipole,axis1=-2,axis2=-1)/3
        target=(1/(de[None,:]-z[:,None])+1/(de[None,:]+z[:,None]))@ds
        gaussian=np.exp(-.5*((grid[:,None]-de[None,:]*HARTREE_EV)/.1)**2)@(2*de*ds)/(.1*np.sqrt(2*np.pi))
        spectrum=2*grid/(np.pi*HARTREE_EV**2)*alpha[:points].imag
        lorentzian=2*grid/(np.pi*HARTREE_EV**2)*target[:points].imag
        av=alpha[points];dv=target[points]
        metrics=[abs(sta-static_target)/abs(static_target),np.linalg.norm(spectrum-gaussian)/np.linalg.norm(gaussian),np.linalg.norm(spectrum-lorentzian)/np.linalg.norm(lorentzian),abs(av.real-dv.real)/abs(dv.real),abs(av.imag-dv.imag)/abs(dv.imag),abs(np.trapezoid(spectrum,grid)-np.trapezoid(gaussian,grid))/abs(np.trapezoid(gaussian,grid))]
        ef,ratio=bands(response.fields[points:]);passive=eigvalsh((response.total_dipole.imag+response.total_dipole.imag.swapaxes(-1,-2))*.5)
        objective=float(np.mean(((ef-ef_ref)/ef_ref)**2)+np.mean(((ratio[1:]-ratio_ref[1:])/ratio_ref[1:])**2)+np.linalg.norm(response.fields[points:]-fields_ref)**2/np.linalg.norm(fields_ref)**2)
        report=dict(factor=float(factor),radius_bohr=float(candidate['dipole_width']),grid_points=points,metrics=list(map(float,metrics)),static_alpha=sta,minimum_static_energy=minimum,minimum_absorptive_eigenvalue=float(passive.min()),laser_stokes_minimum=float(passive[points:].min()),alpha_514=[float(av.real),float(av.imag)],enhancements=ef.tolist(),relative_areas=ratio.tolist(),objective=objective)
        write(path,report);print(json.dumps(report),flush=True);return report
    base=evaluate(1.,251)
    def qualifies(record,baseline):
        return bool(np.all(np.asarray(record['metrics'])<=np.asarray(baseline['metrics'])+2e-8) and record['minimum_static_energy']>0 and record['laser_stokes_minimum']>=-1e-9 and record['minimum_absorptive_eigenvalue']>=baseline['minimum_absorptive_eigenvalue']-1e-8)
    scanned=[evaluate(float(f),251) for f in np.linspace(.7,1.3,25)]
    feasible=[r for r in scanned if qualifies(r,base)]
    base_fine=evaluate(1.,1001)
    final=[evaluate(r['factor'],1001) for r in sorted(feasible,key=lambda r:r['objective'])[:3]]
    best=min([r for r in final if qualifies(r,base_fine)]+[base_fine],key=lambda r:r['objective'])
    # Independent existing iterative solver verification for the selected width.
    z=HARTREE_NM/waves+1j*.0037;beta=(1/(qe[None,:]-z[:,None])+1/(qe[None,:]+z[:,None]))@np.mean(qv*qv,axis=0)
    options=dict(atoms_bohr=xyz,probe_bohr=probe,material=dict(material,dipole_width=best['radius_bohr']),optical_constants=constants,quadrupole_polarizability=beta,quadrupole_static=beta0,return_response=True)
    a=omega_fqfmu_quadrupole_fields(waves,solver='direct',**options);b=omega_fqfmu_quadrupole_fields(waves,solver='matrix_free',**options)
    np.testing.assert_allclose(a.fields,b.fields,rtol=1e-8,atol=1e-10)
    write(out/'result.json',dict(baseline=base_fine,best=best,improved=best['objective']<base_fine['objective']-1e-8,qualified_scan_factors=[r['factor'] for r in feasible],DFT_enhancements=ef_ref.tolist(),DFT_relative_areas=ratio_ref.tolist(),direct_iterative_difference=float(abs(a.fields-b.fields).max()),seconds=time.monotonic()-start,scope='Finite one-dimensional width scan; unchanged tau and effective area. Original infrared input caveat remains explicit.'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('fields','publication','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args();main(args.fields,args.publication,args.output)
