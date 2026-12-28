"""Local finite stationary-point qualification of archived public VB/MM PESs.

Original source bytes are immutable and independently hashed. This driver
uses the documented ChemPotPy energy entry point (angstrom, eV), not a
replacement force field. It does not assert completed SCT/SCTST rates.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import subprocess
import time

import numpy as np
from scipy.optimize import root, minimize, least_squares
from qualify_public_pes import EH_KCAL, MASS_H, gradient, hessian
from start_molecular_rates import modes
from qualify_pas_hch4 import serial

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT/'docs/reports/clary_applications_20261024/extended_polyatomic_campaign_20261025'
SOURCE = DIRECTORY/'alternative_public_PES'
BUILD = ROOT/'tmp/alternative_public_PES_build'
SPECS = {
    'H_NH3': dict(file='NH4_VBMM_2010.f', atoms=['H','N','H','H','H'],
        masses=[MASS_H,14.00307400443,MASS_H,MASS_H,MASS_H],
        reaction='H + NH3 -> H2 + NH2', doi='10.1021/jp1001513',
        seed=[1.35,.90,.05,.86,-.25,-.47]),
    'OH_CH4': dict(file='CH4OH_VBMM_2015.f', atoms=['H','C','H','H','H','O','H'],
        masses=[MASS_H,12.,MASS_H,MASS_H,MASS_H,15.99491461957,MASS_H],
        reaction='OH + CH4 -> H2O + CH3', doi='10.1007/s00214-014-1607-1',
        seed=[1.20,-1.03,-.36,.89,.51,-.36,.08,1.30,.97,1.8])}


class PublicSurface:
    def __init__(self, case):
        self.spec = SPECS[case]
        record = json.loads((DIRECTORY/'alternative_cases.json').read_text())
        expected = next(r['sha256'] for r in record['sources'] if r['file']==self.spec['file'])
        source = SOURCE/self.spec['file']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
            raise ValueError('archived source hash mismatch')
        BUILD.mkdir(exist_ok=True, parents=True)
        library = BUILD/(source.stem+'_'+expected[:12]+'.dylib')
        if not library.exists():
            subprocess.run(['gfortran','-O2','-std=legacy','-fallow-argument-mismatch',
                '-fno-align-commons','-ffixed-line-length-72','-dynamiclib',str(source),
                '-o',str(library)],check=True,capture_output=True,text=True)
        self.library = ctypes.CDLL(str(library))
        self.function = self.library.pes_
        arr = np.ctypeslib.ndpointer(dtype=np.float64,flags='F_CONTIGUOUS')
        self.function.argtypes = [arr,ctypes.POINTER(ctypes.c_int),arr,arr,arr]
        self.calls = 0
        self.hash = expected

    def __call__(self, xyz):
        point = np.asfortranarray(xyz,dtype=np.float64)
        n = len(self.spec['atoms'])
        if point.shape!=(n,3) or not np.all(np.isfinite(point)):
            raise ValueError('finite geometry in declared source atom order required')
        p=np.empty(1,order='F'); g=np.empty((1,n,3),order='F'); d=np.empty((1,1,n,3),order='F')
        flag=ctypes.c_int(0)
        self.function(point,ctypes.byref(flag),p,g,d)
        self.calls+=1
        if not np.isfinite(p[0]):raise FloatingPointError('nonfinite native PES energy')
        # The archived entry point uses precisely this Hartree-to-eV factor.
        return float(p[0])/27.211386*EH_KCAL


def geometry(case,p):
    if case=='H_NH3':
        r,v,u,a,b,c=p
        return np.array([[0,0,r],[0,0,0],[a,b,c],[-a,b,c],[0,u,r+v]])
    r,b,c,a,d,e,u,v,bond,phi=p
    oxygen=np.array([0,u,r+v])
    return np.array([[0,0,r],[0,0,0],[0,b,c],[a,d,e],[-a,d,e],
                     oxygen,oxygen+[0,bond*np.sin(phi),bond*np.cos(phi)]])


def stationary(case):
    tick=time.perf_counter(); spec=SPECS[case]; pes=PublicSurface(case)
    seed=np.array(spec['seed'])
    fun=lambda p:pes(geometry(case,p))
    solutions=[]
    # A bounded, declared seed bank, not an adaptive potential sampling plan.
    seeds=[seed]
    for sign in [-1,1]:
        p=seed.copy()
        if case=='H_NH3':p[2]+=sign*.25
        else:p[9]=sign*1.8;p[6]=sign*.08
        seeds.append(p)
    for i,p in enumerate(seeds):
        if case=='OH_CH4':
            bounds=([1.10,-1.3,-.8,.6,.1,-.8,-.7,.8,.85,-3.1],
                    [1.65,-.6,.1,1.2,.9,.1,.7,1.8,1.1,3.1])
            sol=least_squares(lambda z:gradient(fun,z,h=1e-4),p,
                jac=lambda z:hessian(fun,np.array(z),h=4e-4),bounds=bounds,
                xtol=1e-11,ftol=1e-11,gtol=1e-8,max_nfev=300)
        else:
            sol=root(lambda z:gradient(fun,z,h=1e-4),p,
                     jac=lambda z:hessian(fun,np.array(z),h=4e-4),tol=2e-8)
        xyz=geometry(case,sol.x)
        freq,vec=modes(pes,xyz,np.array(spec['masses']))
        g=gradient(lambda z:pes(z.reshape(xyz.shape)),xyz.ravel(),h=5e-5)
        valid=bool(sum(freq<0)==1 and max(abs(g))<1e-3 and np.isfinite(fun(sol.x)))
        solutions.append(dict(seed_index=i,solver_success=bool(sol.success),
            gradient_max_kcal_A=max(abs(g)),frequencies_cm=freq,
            valid_index_one=valid,parameters=sol.x,xyz_A=xyz,energy_kcal=pes(xyz)))
        print(case,'seed',i,'valid',valid,'gradient',max(abs(g)),'frequencies',freq,flush=True)
        if valid:break
    valid=[r for r in solutions if r['valid_index_one']]
    result=dict(schema='matrix.public_alternative_stationary.v1',case=case,reaction=spec['reaction'],
        original_PES_DOI=spec['doi'],source_sha256=pes.hash,atom_order=spec['atoms'],
        masses_amu=spec['masses'],machine='local laptop',remote_jobs=False,
        source_interface='ChemPotPy pes_: angstrom input; eV output',
        stationary_trials=solutions,qualified_TS=bool(valid),
        complete_four_model_rates_computed=False,PES_energy_calls=pes.calls,
        elapsed_s=time.perf_counter()-tick)
    if valid:
        selected=valid[0];xyz=selected['xyz_A'];et=selected['energy_kcal']
        rng=np.random.default_rng(20261025);Q,_=np.linalg.qr(rng.normal(size=(3,3)))
        result.update(TS=selected,rotation_translation_energy_error_kcal=abs(pes(xyz@Q+[.3,-.2,.1])-et),
            TS_frequency_steps=[dict(step_A=h,frequencies_cm=modes(pes,xyz,np.array(spec['masses']),step=h)[0])
                for h in [4e-4,2e-4,1e-4]])
    target=DIRECTORY/case;target.mkdir(exist_ok=True)
    (target/'stationary_qualification.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    return result


def references(case):
    spec=SPECS[case];pes=PublicSurface(case);target=DIRECTORY/case
    saddle=json.loads((target/'stationary_qualification.json').read_text())
    if not saddle['qualified_TS']:raise ValueError('an index-one TS is required')
    if case=='H_NH3':
        def embedded(z,separation=15.):
            r,a,b,c=z
            return geometry(case,[r,separation-r,0.,a,b,c])
        sol=minimize(lambda z:pes(embedded(z)),[1.01,.82,-.49,-.30],
            method='BFGS',jac=lambda z:gradient(lambda q:pes(embedded(q)),z),
            options=dict(gtol=2e-7,maxiter=300))
        molecular_atoms=[0,1,2,3]
    else:
        def embedded(z,separation=15.):
            r,bond=z
            return geometry(case,[r,-r*np.sqrt(8/9),-r/3,r*np.sqrt(2/3),
                r*np.sqrt(2/9),-r/3,0.,separation-r,bond,np.pi/2])
        sol=minimize(lambda z:pes(embedded(z)),[1.09,.97],method='BFGS',
            jac=lambda z:gradient(lambda q:pes(embedded(q)),z),options=dict(gtol=2e-7))
        molecular_atoms=list(range(5))
    xyz=embedded(sol.x)
    atoms=np.array(molecular_atoms);masses=np.array(spec['masses'])
    def fragment(q):
        point=xyz.copy();point[atoms]=q;return pes(point)
    f,v=modes(fragment,xyz[atoms],masses[atoms])
    if min(f)<=0:raise ValueError('nonpositive reactant molecular vibration')
    result=dict(schema='matrix.public_alternative.references.v1',case=case,
        reactant_embedded_xyz_A=xyz,reactant_molecular_indices=atoms,
        reactant_frequencies_cm=f,reactant_energy_kcal=pes(xyz),
        classical_forward_barrier_kcal=saddle['TS']['energy_kcal']-pes(xyz),
        asymptotic_control_15_to_20_A_kcal=pes(embedded(sol.x,20.))-pes(xyz),
        optimizer_success=bool(sol.success),optimizer_gradient_max=max(abs(sol.jac)),
        finite_embedding_distance_A=15.,complete_rates_computed=False)
    (target/'references.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    print(case,'reactant reference',serial(result),flush=True)
    return result


def smith_chart(case,xyz,label,*,minimum=False):
    from matrix_smith import write_reaction_path_build_sections_from_cartesian
    from matrix_smith.definition import write_sonic_build_sections_from_cartesian
    from matrix_smith.definition_io import _symmetry_operations
    from matrix_smith.reaction_path import bond_change_analysis_definition
    from matrix_core import read_sectioned_lines
    target=DIRECTORY/case;spec=SPECS[case]
    n=len(xyz);source=target/(label+'.xyz');out=target/(label+'.xyzin')
    atoms=spec['atoms'][:n]
    source.write_text(str(n)+'\nCommon channel symmetry cap Cs\n'+'\n'.join(
        a+' '+' '.join(f'{q:.14g}' for q in row) for a,row in zip(atoms,xyz))+'\n')
    if minimum:
        chart=write_sonic_build_sections_from_cartesian(source,out,symmetrize=True,
            symmetry_group='Cs',fragment_context='minimum')
    else:
        chart=write_reaction_path_build_sections_from_cartesian(source,out,symmetry_group='Cs')
        canonical=chart
        try:
            chart=bond_change_analysis_definition(chart,atom_symbols=atoms,
                symmetry_operations=_symmetry_operations(read_sectioned_lines(out)))
        except ValueError as exc:
            # The opt-in analysis is admissible only if it retains full rank.
            # Retain the original native chart when its completion is unavailable.
            (target/(label+'_analysis_chart_control.json')).write_text(json.dumps(dict(
                analysis_accepted=False,reason=str(exc),selected_chart='canonical SMITH',
                canonical_rank=canonical.rank,point_group=canonical.point_group),indent=2)+'\n')
            chart=canonical
    if chart.rank!=3*n-6:raise ValueError('SMITH molecular tangent rank mismatch')
    return chart


def acquire_fields(case):
    from matrix_gf import acquire_tiered_anharmonic
    from qualify_pas_hch4 import Provider,native_metric_jet
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
    from hch4_statistical_fields import intrinsic_restriction
    tick=time.perf_counter();target=DIRECTORY/case;spec=SPECS[case];pes=PublicSurface(case)
    ref=json.loads((target/'references.json').read_text())
    saddle=json.loads((target/'stationary_qualification.json').read_text())
    masses=np.array(spec['masses']);records=[]
    for label in ['TS','reactant']:
        if label=='TS':xyz=np.array(saddle['TS']['xyz_A']);fn=pes;mass=masses
        else:
            embedding=np.array(ref['reactant_embedded_xyz_A']);indices=np.array(ref['reactant_molecular_indices'])
            xyz=embedding[indices];mass=masses[indices]
            def fn(q):
                point=embedding.copy();point[indices]=q;return pes(point)
        chart=smith_chart(case,xyz,label,minimum=label=='reactant')
        canonical=np.array(chart.reference_coordinates_angstrom)
        if label=='reactant':
            # SOOP duals are expressed in SMITH's canonical Cartesian frame.
            # Rotate the entire embedding, including the distant partner.
            center=np.average(xyz,axis=0,weights=mass)
            destination=np.average(canonical,axis=0,weights=mass)
            U,_,V=np.linalg.svd((xyz-center).T@(mass[:,None]*(canonical-destination)))
            rotation=U@V
            if np.linalg.det(rotation)<0:U[:,-1]*=-1;rotation=U@V
            embedding=(embedding-center)@rotation+destination
        xyz=canonical
        freq,vectors=modes(fn,xyz,mass)
        provider=Provider(fn,xyz,freq,vectors,'internal',chart,masses=mass)
        n=len(freq)
        scans=[acquire_tiered_anharmonic(provider.energy,provider.gradient,provider.hessian,
            np.zeros(n),reaction_mode=0,primary_modes=range(1,n),steps=h) for h in [.04,.06]]
        C,Q=[np.nan_to_num((.06**2*scans[0][k]-.04**2*scans[1][k])/(.06**2-.04**2))
             for k in ['cubic','quartic']]
        metric=native_metric_jet(provider)
        packet=dict(hessian=scans[0]['reference_hessian'],cubic=C,quartic=Q,
            **dict(zip(['G','G1','G2','scalar'],metric)),xyz=xyz,frequencies_cm=freq,vectors=vectors)
        np.savez_compressed(target/(label+'_full_field.npz'),**packet)
        active=np.arange(1,n) if label=='TS' else np.arange(n)
        if case=='OH_CH4' and label=='TS':active=np.arange(2,n)
        if case=='H_NH3' and label=='reactant':active=np.arange(1,n)
        field=intrinsic_restriction(packet,active)
        ground=anharmonic_zero_point_energy(field)
        hdc=solve_sonic_hdcpt2(field,temperatures_K=(200.,300.,500.,1000.),partition_model='oscillator')
        row=dict(label=label,rank=chart.rank,point_group=chart.point_group,
            zero_point_cm=ground['zero_point_cm'],frequencies_cm=hdc.harmonic_frequencies_cm,
            fundamentals_cm=hdc.fundamentals_cm,x_matrix_cm=hdc.x_matrix_cm,
            derivative_packets=dict(provider.packet_calls),
            scope='full paired-quartic reference; four-distinct quartics zero; SAM excludes independently treated LAM',
            retained_original_mode_indices=active,
            excluded_LAM_mode_index=(1 if case=='OH_CH4' and label=='TS' else 0 if case=='H_NH3' and label=='reactant' else None),
            LAM_replaced=True,complete_rates_computed=False)
        (target/(label+'_bound_hdc.json')).write_text(json.dumps(serial(row),indent=2)+'\n')
        records.append(row);print(case,label,'native field ready; vacuum',ground['zero_point_cm'],flush=True)
    result=dict(case=case,records=records,elapsed_s=time.perf_counter()-tick)
    (target/'field_qualification.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    return result


def saddle_normal_form(case):
    import pickle
    from math import comb
    from matrix_trinity import TransitionStateField,solve_transition_state_normal_form
    target=DIRECTORY/case;packet=dict(np.load(target/'TS_full_field.npz'))
    ref=json.loads((target/'references.json').read_text())
    from hch4_statistical_fields import intrinsic_restriction
    active=np.array([i for i in range(len(packet['hessian'])) if not(case=='OH_CH4' and i==1)])
    field=intrinsic_restriction(packet,active)
    lam_shift=0.
    if case=='OH_CH4':lam_shift=json.loads((target/'TS_torsion_DVR.json').read_text())['ground_energy_cm']
    modal=TransitionStateField.from_trinity(field,barrier_energy_cm=ref['classical_forward_barrier_kcal']*349.755088066+lam_shift,
        basis_id=case+':automatic_SMITH_Cs')
    n=len(modal.signed_frequencies_cm)
    budget=max(100000,comb(2*n+3,4)+comb(2*n+1,2)+1)
    tick=time.perf_counter()
    result=dict(case=case,completed=False,maximum_terms=budget,maximum_bracket_pairs=5000000,
        resonance_window_cm=100.,complete_rates_computed=False)
    (target/'normal_form.json').write_text(json.dumps(result,indent=2)+'\n')
    try:
        value=solve_transition_state_normal_form(modal,resonance_window_cm=100.,maximum_terms=budget)
        (target/'normal_form.pickle').write_bytes(pickle.dumps(value))
        result.update(completed=True,diagnostics=value.diagnostics)
    except (MemoryError,ValueError,FloatingPointError) as exc:result['reason']=str(exc)
    result['elapsed_s']=time.perf_counter()-tick
    (target/'normal_form.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    print(case,'normal form',serial(result),flush=True)
    return result


def frozen_path(case):
    from scipy.linalg import null_space
    from scipy.optimize import linear_sum_assignment
    from h_ch4_internal_path import adaptive_irc,rigid_basis
    from qualify_pas_hch4 import Provider,CM_PER_HARTREE,BOHR_ANG
    spec=SPECS[case];target=DIRECTORY/case;pes=PublicSurface(case)
    ts=json.loads((target/'stationary_qualification.json').read_text())['TS']
    reference=json.loads((target/'references.json').read_text())
    xyz=np.array(ts['xyz_A']);masses=np.array(spec['masses']);n=3*len(xyz)-6
    chart=smith_chart(case,xyz,'TS');xyz=np.array(chart.reference_coordinates_angstrom)
    freq,vectors=modes(pes,xyz,masses)
    roots=np.repeat(np.sqrt(masses),3)
    arcs=np.array([.01,.05,.15,.3,.5,.7,1.,1.4,1.8,2.2,2.6,3.])
    plan=dict(schema='matrix.public_alternative.frozen_path.v1',case=case,
        arc_A_sqrt_amu=np.r_[-arcs[::-1],0.,arcs].tolist(),field_budget=25,
        automatic_extra_points=False,coordinate_symmetry_cap='Cs',
        independent_initial_displacement_check_pending=True)
    output=target/'path_plan.json'
    if output.exists() and json.loads(output.read_text())!=plan:raise ValueError('frozen path plan changed')
    output.write_text(json.dumps(plan,indent=2)+'\n')
    points=[dict(arc_A_sqrt_amu=0.,xyz_A=xyz,frequencies_cm=freq[1:],vectors=vectors[:,1:],
        tangent=vectors[:,0],electronic_cm=reference['classical_forward_barrier_kcal']*349.755088066)]
    result=dict(case=case,completed=False,points=points,rejected_fields=[],failures=[],
        plan='path_plan.json',complete_rates_computed=False)
    def save():
        (target/'path.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    save()
    for side in [-1,1]:
        try:
            sol,_=adaptive_irc(pes,xyz,masses,vectors[:,0],side,length=3.01,
                gradient_stop=1e-3,maximum_rhs_calls=20000,return_partial_on_budget=True)
        except RuntimeError as exc:
            result['failures'].append(dict(branch=side,reason=str(exc)))
            save();continue
        previous=vectors[:,1:]
        for arc in arcs:
            if arc>sol.t[-1]:
                result['failures'].append(dict(arc=side*float(arc),reason='beyond qualified IRC endpoint; no extrapolation'))
                save();continue
            point=(sol.sol(arc)/roots).reshape(xyz.shape)
            try:
                frame=null_space(rigid_basis(point,masses).T)
                provider=Provider(pes,point,np.ones(n),frame,'internal',chart,masses=masses)
                z=np.zeros(n);H=provider.hessian(z);J=provider.jacobian(z);g=provider.gradient(z)
                metric=(roots[:,None]*J).T@(roots[:,None]*J)
                eig,u=np.linalg.eigh(metric);inverse=(u/np.sqrt(eig))@u.T
                tangent=inverse@g;tangent/=np.linalg.norm(tangent)
                bath=null_space(tangent[None,:]);eig,u=np.linalg.eigh(bath.T@inverse@H@inverse@bath)
                w=np.sign(eig)*np.sqrt(abs(eig)*BOHR_ANG**2/CM_PER_HARTREE)*5140.4871437158
                bath=roots[:,None]*J@inverse@bath@u
                order=linear_sum_assignment(-abs(previous.T@bath))[1];bath=bath[:,order];w=w[order]
                bath*=np.where(np.sum(previous*bath,axis=0)<0,-1.,1.)[None,:];previous=bath
                g=gradient(lambda z:pes(z.reshape(xyz.shape)),point.ravel())/roots
                row=dict(arc_A_sqrt_amu=side*float(arc),xyz_A=point,frequencies_cm=w,
                    vectors=bath,tangent=-side*g/np.linalg.norm(g),
                    electronic_cm=(pes(point)-reference['reactant_energy_kcal'])*349.755088066)
                result['points' if min(w)>0 else 'rejected_fields'].append(row)
                print(case,'frozen path',side*arc,'lowest transverse',min(w),flush=True)
            except (ValueError,np.linalg.LinAlgError) as exc:
                result['failures'].append(dict(arc=side*float(arc),reason=str(exc)))
            save()
    points.sort(key=lambda row:row['arc_A_sqrt_amu']);result['completed']=True;save()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=list(SPECS),required=True)
    parser.add_argument('--phase',choices=['stationary','references','fields','normal','path'],default='stationary')
    args=parser.parse_args();{'stationary':stationary,'references':references,'fields':acquire_fields,'normal':saddle_normal_form,'path':frozen_path}[args.phase](args.case)
