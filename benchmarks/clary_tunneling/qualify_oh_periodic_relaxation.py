"""Finite-angle harmonic relaxation at the two already approved OH+CH4 grids.

Only the archived 25 angles at TS and s=-.15 are replayed. No angular or IRC
center is added. Cartesian derivatives use the existing fixed stencils; every
completed packet is fingerprinted and resumed. This qualifies the angular
closure and same-level SAM reduction, not absolute molecular accuracy.
"""
import hashlib,json,socket,subprocess
from dataclasses import replace
import numpy as np
from qualify_oh_ch4_sam_lam import rotate
from complete_reference_lam_paths import ROOT,DIRECTORY,SPECS
from qualify_alternative_reactions import PublicSurface,BUILD,SOURCE
from qualify_pas_hch4 import Provider
from h_ch4_internal_path import rigid_basis
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_smith.reaction_path import bond_change_analysis_definition
from matrix_smith.definition_io import _symmetry_operations
from matrix_core import read_sectioned_lines
from matrix_dvr.msr import periodic_rotor_levels_variable_inertia
from scipy.special import logsumexp
from matrix_kinetics.rates import HC_OVER_KB_CM_K

OUT=ROOT/'docs/reports/oh_periodic_relaxation_20261027'

def fourier(phi,y,degree=6):
    from matrix_dvr.analytic_surface import fit_analytic_surface
    phi=np.asarray(phi);y=np.asarray(y);scalar=y.ndim==1
    columns=y[:,None] if scalar else y
    fits=[fit_analytic_surface(phi,columns[:,i],degree=degree,family='fourier')for i in range(columns.shape[1])]
    c=np.column_stack([fit.coefficients for fit in fits]);origin=float(min(phi))
    omega=2*np.pi/fits[0].period
    def evaluate(x,derivative=False):
        x=np.asarray(x)
        if not derivative:result=fits[0].design(x)@c
        else:
            phase=omega*(x-origin);basis=[np.zeros(len(x))]
            for k in range(1,degree+1):basis.extend((-omega*k*np.sin(k*phase),omega*k*np.cos(k*phase)))
            result=np.column_stack(basis)@c
        return result[:,0] if scalar else result
    return evaluate

def run():
    if socket.gethostname()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
    OUT.mkdir(parents=True,exist_ok=True)
    case='OH_CH4';folder=DIRECTORY/case;spec=SPECS[case];mass=np.array(spec['masses']);roots=np.repeat(np.sqrt(mass),3)
    # Linux shared object from the identical archived source; no source edit.
    source=SOURCE/spec['file'];sha=hashlib.sha256(source.read_bytes()).hexdigest();BUILD.mkdir(parents=True,exist_ok=True)
    library=BUILD/(source.stem+'_'+sha[:12]+'.dylib')
    if not library.exists():subprocess.run(['gfortran','-O2','-std=legacy','-fno-align-commons','-ffixed-line-length-72','-shared','-fPIC',str(source),'-o',str(library)],check=True)
    pes=PublicSurface(case)
    raw=dict(np.load(folder/'TS_full_field.npz'));path=json.loads((folder/'path.json').read_text())
    definition=bond_change_analysis_definition(read_gic_definition_from_xyzin(folder/'TS.xyzin'),atom_symbols=spec['atoms'],symmetry_operations=_symmetry_operations(read_sectioned_lines(folder/'TS.xyzin')))
    angles=np.array(json.loads((folder/'TS_torsion_plan.json').read_text())['angles_rad']);assert len(angles)==25
    diagnostics=[]
    for arc in (0.,-.15):
        label=f'{arc:+.2f}';directory=OUT/label;directory.mkdir(exist_ok=True)
        data=dict(raw)
        if arc:
            r=next(r for r in path['points']+path['rejected_fields']if r['arc_A_sqrt_amu']==arc)
            data.update(xyz=np.array(r['xyz_A']),vectors=np.column_stack([r['tangent'],r['vectors']]),frequencies_cm=np.r_[raw['frequencies_cm'][0],r['frequencies_cm']])
        xyz=data['xyz'];reaction=data['vectors'][:,0]/roots;reference=data['vectors'][:,2:]
        lowering=[];deltas=[];centers=[]
        for j,phi in enumerate(angles):
            target=directory/f'angle_{j:02d}.npz'
            fingerprint=hashlib.sha256(source.read_bytes()+xyz.tobytes()+np.array([phi]).tobytes()+(OUT/'acquisition_source.txt').read_bytes()).hexdigest()
            if target.exists():
                packet=np.load(target)
                if str(packet['fingerprint'])!=fingerprint:raise ValueError('checkpoint input changed')
                lower=float(packet['lowering_cm']);delta=packet['delta_xyz_A'];x=packet['xyz_A']
            else:
                x=rotate(xyz,phi);dh=1e-5
                J=np.column_stack([((rotate(xyz+dh*e.reshape(xyz.shape),phi)-rotate(xyz-dh*e.reshape(xyz.shape),phi))/(2*dh)).ravel()for e in np.eye(xyz.size)])
                r=roots*(J@reaction);t=roots*((rotate(xyz,phi+dh)-rotate(xyz,phi-dh))/(2*dh)).ravel()
                rigid=np.linalg.qr(rigid_basis(x,mass),mode='reduced')[0];q=np.linalg.qr(np.column_stack([rigid,r,t]),mode='reduced')[0]
                projected=roots[:,None]*(J@(reference/roots[:,None]));projected-=q@(q.T@projected)
                U,_,V=np.linalg.svd(projected,full_matrices=False);bath=U@V
                act=np.column_stack([r,t]);act-=rigid@(rigid.T@act);act=np.linalg.qr(act,mode='reduced')[0]
                local=replace(definition,reference_coordinates_angstrom=tuple(map(tuple,x)))
                provider=Provider(pes,x,abs(data['frequencies_cm']),np.column_stack([act,bath]),'internal',local,masses=mass)
                provider.chart=build_eckart_constrained_gic_chart(local,x,mass,tolerance=2e-12,max_iterations=64)
                h=provider.hessian(np.zeros(15))[2:,2:];g=provider.gradient(np.zeros(15))[2:]
                if np.min(np.linalg.eigvalsh(h))<=0:raise ValueError('unstable conditional SAM; no repair')
                displacement=-np.linalg.solve(h,g);lower=float(-.5*g@displacement)
                delta=(provider.jacobian(np.zeros(15))[:,2:]@displacement).reshape(x.shape)
                np.savez_compressed(target,xyz_A=x,delta_xyz_A=delta,lowering_cm=lower,fingerprint=fingerprint)
            lowering.append(lower);deltas.append(delta);centers.append(x)
            print('ANGLE',label,j,'lowering',lower,flush=True)
        lowering=np.array(lowering);deltas=np.array(deltas);centers=np.array(centers)
        old=ROOT/'docs/reports/oh_ch4_improvement_audit_20261025'/('bottleneck_sam_lam_anharmonic_profile.json'if arc else 'sam_lam_anharmonic_profile.json')
        old=json.loads(old.read_text());potential=np.array([r['potential_cm']for r in old['rows']])
        error=float(max(abs(lowering-np.array([r['quadratic_SAM_relaxation_lowering_cm']for r in old['rows']]))))
        # Frozen/relaxed Cartesian curves use a common periodic Fourier fit.
        hold=np.array([3,7,11,15,19]);keep=np.ones(25,bool);keep[hold]=False
        energyfit=fourier(angles[keep],(potential-lowering)[keep]);energyerror=float(max(abs(energyfit(angles[hold])-(potential-lowering)[hold])))
        if error>1e-6:raise ValueError('archived source replay differs beyond numerical roundoff')
        if energyerror>10.:raise ValueError('finite-angle fit failed; no extra source observations permitted')
        relaxationfit=fourier(angles,lowering);pointfit=fourier(angles,centers.reshape(25,-1));deltafit=fourier(angles,deltas.reshape(25,-1))
        grid=np.linspace(0,2*np.pi,4097);unrelaxed=pointfit(grid);uprime=pointfit(grid,True);relaxed=unrelaxed+deltafit(grid);rprime=uprime+deltafit(grid,True)
        def inertia(points,velocity):
            out=[]
            for x,v in zip(points,velocity):
                rigid=np.linalg.qr(rigid_basis(x.reshape(-1,3),mass),mode='reduced')[0]
                tangent=roots*v;tangent-=rigid@(rigid.T@tangent);out.append(tangent@tangent)
            return np.array(out)
        i0=inertia(unrelaxed,uprime);i1=inertia(relaxed,rprime)
        if min(i0.min(),i1.min())<=0:raise ValueError('nonpositive relaxed inertia')
        v0=fourier(angles,potential)(grid);v1=v0-relaxationfit(grid)
        l0=periodic_rotor_levels_variable_inertia(grid,v0,i0,basis_size=121)['levels_cm'];l1=periodic_rotor_levels_variable_inertia(grid,v1,i1,basis_size=121)['levels_cm']
        temp=np.array([200,250,300,400,500,600,800,1000]);beta=HC_OVER_KB_CM_K/temp
        partition_ratio=np.exp(logsumexp(-beta[:,None]*l1,axis=1)-logsumexp(-beta[:,None]*l0,axis=1))
        omit_energy=float(max(abs(relaxationfit(grid))));omit_inertia=float(max(abs(i1/i0-1)))
        selected=0 if omit_energy<=10 and omit_inertia<=.01 else 13
        row=dict(arc=arc,angular_points=25,independent_archived_lowering_replay_error_cm=error,heldout_relaxed_energy_error_cm=energyerror,omitted_relaxation_bound_cm=omit_energy,omitted_relative_inertia=omit_inertia,selected_SAM_count=selected,all_SAM_count=13,temperatures_K=temp.tolist(),all_vs_zero_SAM_partition_ratio=partition_ratio.tolist(),DVR_ground_shift_cm=float(l1[0]-l0[0]),scope='finite-angle quadratic SAM relaxation and induced curve inertia; not full nonlinear relaxation or complete molecular rates',positive_inertia=True)
        diagnostics.append(row);np.savez_compressed(directory/'DVR.npz',levels_all_SAM_cm=l1,levels_zero_SAM_cm=l0,grid=grid,relaxed_potential_cm=v1,inertia=i1)
        (OUT/'qualification.json').write_text(json.dumps(dict(compute_host=socket.gethostname(),new_angular_centers=0,new_IRC_centers=0,rows=diagnostics,complete=len(diagnostics)==2),indent=2)+'\n')
    print('OH_PERIODIC_DONE',diagnostics,flush=True)
if __name__=='__main__':run()
