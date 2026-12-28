"""NH2+HBr anisotropic outer capture and energy-grained N2 pressure response.

Only archived fragment properties/statistics are used. The multipole outer
model is an explicit extension of the paper's isotropic long-range law, not
an off-path validation of its chemical PES. No electronic calculations.
"""
from pathlib import Path
import sys, os, json, subprocess, hashlib, time
ROOT=Path(os.environ.get('MATRIX_ME_RUN_ROOT',Path(__file__).resolve().parents[2]))
for src in (ROOT/'packages').glob('*/src'):sys.path.insert(0,str(src))
import numpy as np
from scipy.constants import h,k
from scipy.special import gamma
from scipy.integrate import trapezoid
from scipy.sparse import csc_matrix
from matrix_kinetics.vrc_tst import RigidFragment,PivotFacet,CanonicalVRC,HARTREE_J
from matrix_kinetics.vrc_resolved import variational_energy_flux,energy_surface_flux,rigid_partition_per_cm3,CM_J, variational_resolved_flux
from matrix_kinetics.master_equation.network import MasterEquationBuilder,ChemicalMasterEquation
from matrix_kinetics.master_equation.states import StateMeasure,rates_from_crp,association_from_shared_crp
from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp
from matrix_kinetics.master_equation.collisions import ExponentialDownOperator,bath_collision_frequency
import matrix_rovib, matrix_zaff
matrix_rovib.__path__.insert(0,str(ROOT/'packages/matrix-rovib/src/matrix_rovib'))
matrix_zaff.__path__.insert(0,str(ROOT/'packages/matrix-zaff/src/matrix_zaff'))
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from matrix_zaff.fragment_dipole import FragmentDipoleInteraction
from matrix_zaff.fragment_capture_tail import NeutralFragmentCaptureTail,BOHR_A

TGRID=np.array([200.,298.,500.,1000.])


def records(source):
    import importlib.util
    spec=importlib.util.spec_from_file_location('published_nh3br',source/'dos_pasos.py')
    model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model)
    data=json.loads((source/'si_abinitio.json').read_text())
    a=np.array([row[1:] for row in data['nh2']['geom']],float)
    b=np.array([row[1:] for row in data['hbr']['geom']],float)
    ma=np.array([14.003074,1.007825,1.007825]);mb=np.array([78.918338,1.007825])
    return model,(RigidFragment(a,ma),RigidFragment(b,mb))


def capture(source,out,power,resolve_j=False):
    model,fragments=records(source);a,b=fragments
    base=np.vstack((a.coordinates_angstrom,b.coordinates_angstrom+np.array([0,0,8.])))
    debye_e_bohr=0.393430307
    dipoles=np.array([[0,0,-1.82],[0,0,-.827]])*debye_e_bohr
    maps=FragmentDipoleInteraction.from_references(base,((0,1,2),(3,4)),np.r_[a.masses_amu,b.masses_amu],dipoles,
        (1.90/BOHR_A**3,3.61/BOHR_A**3),provenance='NH3/Br paper permanent fragment dipoles and isotropic polarizabilities')
    c6,london,induction=model.C6_SI()
    tail=NeutralFragmentCaptureTail(*dipoles,1.90/BOHR_A**3,3.61/BOHR_A**3,
        london/27.211386245981/BOHR_A**6,'paper London term; tensor-resolved permanent dipoles and induction')
    def angular(xyz):
        r=np.einsum('a,naj->nj',maps.center_weights,xyz)
        mu=np.einsum('ka,naj->nkj',maps.dipole_weights,xyz/BOHR_A)
        return tail.batch_energy(r,dipole_a_e_bohr=mu[:,0],dipole_b_e_bohr=mu[:,1])
    def isotropic(xyz):
        r=np.linalg.norm(np.einsum('a,naj->nj',maps.center_weights,xyz),axis=1)
        return -c6*1e60/r**6/HARTREE_J
    radii=np.r_[np.arange(1.5,8.01,.25),9.,10.,12.,16.,24.]
    surfaces=tuple((PivotFacet((0.,0.,0.),(0.,0.,0.),float(r)),) for r in radii)
    energy=np.arange(0.,24000.1,25.)
    result={}
    for label,evaluator,level,reps in [('isotropic',isotropic,4,2),('anisotropic',angular,power,4)]:
        level=power if resolve_j else level
        path=out/(f'outer_EJ_{label}_balanced_p{level}.npz' if resolve_j else f'outer_{label}_p{level}.npz')
        if path.exists():
            saved=np.load(path);result[label]={key:saved[key] for key in saved.files};continue
        engine=CanonicalVRC(a,b,evaluator,potential_id='nh3br-'+label+'-longrange-v1',rotationally_invariant=True,
            cache_directory=out/f'cache_{label}',workers=4,batch_size=2048,evaluator_thread_safe=True)
        start=time.perf_counter()
        if resolve_j:
            fluxj=variational_resolved_flux(engine,surfaces,energy,np.arange(321.),reference='NH2+HBr ground',
                seed=41201,power=level,replicates=reps,include_separated_asymptote=True,angular_sampling='balanced-inertia')
            from matrix_kinetics.vrc_resolved import EnergySurfaceFlux
            flux=EnergySurfaceFlux(energy,fluxj.crp.sum(axis=0),fluxj.standard_error.sum(axis=0),
                fluxj.replicate_crp.sum(axis=1),'NH2+HBr ground',fluxj.provenance)
        else:
            flux=variational_energy_flux(engine,surfaces,energy,reference='NH2+HBr ground',seed=41201,
                power=level,replicates=reps)
        q=rigid_partition_per_cm3(a,b,TGRID)
        values=np.array([[trapezoid(row*np.exp(-energy*CM_J/(k*T)),energy*CM_J)/h/Q
            for T,Q in zip(TGRID,q)] for row in flux.replicate_crp])
        selected=np.array(flux.provenance['selected_surface_indices'])
        boundary=(selected==0)|(selected==len(surfaces)-1)
        boundary_curve=np.where(boundary,fluxj.crp,0.).sum(axis=0) if resolve_j else np.where(boundary,flux.crp,0.)
        boundary_thermal=[]
        for T in TGRID:
            weight=flux.crp*np.exp(-energy*CM_J/(k*T))
            boundary_thermal.append(float(trapezoid(boundary_curve*np.exp(-energy*CM_J/(k*T)),energy)/trapezoid(weight,energy)))
        # Independent fixed-surface Laplace check includes the full angular measure.
        fixed=(PivotFacet((0.,0.,0.),(0.,0.,0.),5.),)
        direct=engine.estimate(fixed,TGRID,seed=41999,min_power=level,max_power=level,
            replicates=reps,relative_tolerance=.02)
        check_energy=np.arange(-3000.,24000.1,25.)
        fixedflux=energy_surface_flux(engine,fixed,check_energy,reference='NH2+HBr ground',seed=41999,power=level,replicates=reps,open_threshold_cm=-3000.)
        reconstructed=np.array([trapezoid(fixedflux.crp*np.exp(-check_energy*CM_J/(k*T)),check_energy*CM_J)/h/Q for T,Q in zip(TGRID,q)])
        row=dict(energy_cm=energy,crp=flux.crp,replicate_crp=flux.replicate_crp,radii=radii,selected=selected,
            rates=values.mean(axis=0),standard_error=values.std(axis=0,ddof=1)/np.sqrt(reps),
            boundary_thermal_fraction=np.array(boundary_thermal),
            fixed_surface_laplace_relative_difference=reconstructed/np.array(direct.rates_cm3_molecule_s)-1,
            elapsed_s=np.array(time.perf_counter()-start))
        if resolve_j:
            row['J']=fluxj.j;row['resolved_crp']=fluxj.crp
            row['replicate_resolved_crp']=fluxj.replicate_crp
            row['j_tail_above_240_fraction']=np.array([trapezoid(fluxj.crp[240:].sum(axis=0)*np.exp(-energy*CM_J/(k*T)),energy)/trapezoid(flux.crp*np.exp(-energy*CM_J/(k*T)),energy) for T in TGRID])
        np.savez_compressed(path,**row);result[label]=row
        print('CAPTURE',label,level,'rates',row['rates'],'2SE',2*row['standard_error']/row['rates'],flush=True)
    if resolve_j:
        for label,row in result.items():
            old_boundary=row['boundary_thermal_fraction'].copy()
            boundary=(row['selected']==0)|(row['selected']==len(radii)-1)
            boundary_curve=np.where(boundary,row['resolved_crp'],0.).sum(axis=0)
            row['boundary_thermal_fraction']=np.array([trapezoid(boundary_curve*np.exp(-row['energy_cm']*CM_J/(k*T)),row['energy_cm'])/trapezoid(row['crp']*np.exp(-row['energy_cm']*CM_J/(k*T)),row['energy_cm']) for T in TGRID])
            if not np.allclose(old_boundary,row['boundary_thermal_fraction'],rtol=0,atol=1e-14):
                np.savez_compressed(out/f'outer_EJ_{label}_balanced_p{power}.npz',**row)
    summary=dict(temperatures_K=TGRID.tolist(),power=power,long_range_model='permanent dipole-dipole + anisotropic induction + London dispersion',
        coordinate_surface='center-of-mass separation; all relative orientations integrated, no fitted attachment positions',
        energy_only=not resolve_j,fragment_dipoles_D=[1.82,.827],polarizabilities_A3=[1.90,3.61],
        london_eV_A6=london,source_isotropic_induction_eV_A6=induction,
        radii_A=radii.tolist(),results={key:{k:v.tolist() for k,v in row.items() if k not in ('energy_cm','crp','replicate_crp','selected','radii','resolved_crp','replicate_resolved_crp','J')} for key,row in result.items()})
    (out/(f'capture_EJ_summary_p{power}.json' if resolve_j else f'capture_summary_p{power}.json')).write_text(json.dumps(summary,indent=2)+'\n')
    return model,fragments,result


def oscillator_convolution(values,frequencies,step,limit):
    result=values.copy()
    for nu in frequencies:
        spectrum=np.arange(int(np.ceil(limit/nu))+1)*nu
        result=convolve_discrete_measure(result,step,spectrum,np.ones(len(spectrum)),algorithm='positive_direct')[:len(values)]
    return result


def rovib_counts(species,step,limit,model,cumulative=False):
    edges=np.arange(int(np.ceil(limit/step))+2)*step
    qrot_coefficient=model.qrot(species,1.)
    coefficient=qrot_coefficient*model.hc_over_k**1.5/gamma(2.5)
    if cumulative:
        base=coefficient*edges**1.5
    else:
        base=coefficient*np.diff(edges**1.5)
    return oscillator_convolution(base,species['vib'],step,limit)


def pressure(source,out,power):
    model,fragments=records(source);a,b=fragments
    outer=np.load(out/f'outer_EJ_anisotropic_balanced_p{power}.npz')
    rows=[];checks=[]
    # Single, declared finite study; extra cases verify grids and bath parameters.
    cases=[(T,12.5,24000.,200.,4.5,'baseline') for T in TGRID]
    cases += [(298.,s,24000.,200.,4.5,'grain') for s in (25.,6.25)]
    cases += [(298.,12.5,upper,200.,4.5,'ceiling') for upper in (12000.,18000.)]
    cases += [(T,12.5,24000.,alpha,diameter,'bath') for T in (200.,298.,1000.)
              for alpha,diameter in ((100.,4.5),(400.,4.5),(200.,4.),(200.,5.))]
    cases += [(T,12.5,24000.,200.,4.5,'fast-bath') for T in (200.,298.)]
    for T,step,limit,alpha300,diameter,kind in cases:
        name=f'T{T:g}_h{step:g}_E{limit:g}_a{alpha300:g}_d{diameter:g}'+('_fastbath' if kind=='fast-bath' else '')
        target=out/f'pressure_balanced_p{power}_{name}.json'
        previous=json.loads(target.read_text()) if target.exists() else None
        if previous is not None and (kind!='fast-bath' or any(r['P_atm']==1e7 for r in previous['rows'])):
            rows.extend(previous['rows']);checks.append(previous['check']);continue
        cp=-3.51*349.755088;ts=-2.07*349.755088
        counts=rovib_counts(model.species['CP'],step,limit-cp,model)
        energy=cp+(np.arange(len(counts))+.5)*step
        active=(counts>0)&(energy<limit)
        energy=energy[active];counts=counts[active]
        states=StateMeasure('CP',energy,np.full(len(energy),step),np.log(counts),
            'NH2+HBr ground',('rovibrational',))
        # All rotational momenta already belong to the VRC flux. Add SAM once.
        ext_energy=np.arange(0.,limit+2*step,step)
        rigid=np.interp(ext_energy,outer['energy_cm'],outer['crp'])
        source_vib=model.species['NH2']['vib']+model.species['HBr']['vib']
        ext_crp=oscillator_convolution(rigid,source_vib,step,limit)
        outer_crp=average_resolved_crp(ext_energy,ext_crp,energy,np.full(len(energy),step),closed_below_support=True)
        inner_base=rovib_counts(model.species['TS'],step,limit-ts,model,cumulative=True)
        inner_crp=average_resolved_crp(ts+np.arange(len(inner_base))*step,inner_base,energy,np.full(len(energy),step),closed_below_support=True)
        pair=float(rigid_partition_per_cm3(a,b,[T])[0]*model.qvib(source_vib,T))
        total,incoming,back=association_from_shared_crp(states,outer_crp,T,reactant_log_partition_per_cm3=np.log(pair))
        product=rates_from_crp(states,inner_crp)
        builder=MasterEquationBuilder((states,),T)
        builder.add_sink('CP','return',back);builder.add_sink('CP','products',product)
        chemical=builder.build();source_vector=total*incoming
        collision=bath_collision_frequency(T,101325.,1.,well_mass_amu=float(sum(a.masses_amu)+sum(b.masses_amu)),
            bath_mass_amu=28.0134,collision_diameter_angstrom=diameter)
        bath=ExponentialDownOperator(states,T,alpha300*(T/300.)**.85,collision)
        matrix=csc_matrix(bath.dense_matrix(maximum_states=5000))
        pi=np.exp(states.thermal_log_weights(T)-max(states.thermal_log_weights(T)))
        thermal_defect=float(np.linalg.norm(matrix@pi,1)/max(collision*np.linalg.norm(pi,1),1.))
        qcp=float(np.sum(counts*np.exp(-model.hc_over_k*(energy-cp)/T)))
        qexact=model.Q(model.species['CP'],T)
        thermal_inner=float(np.sum(counts*np.exp(-model.hc_over_k*energy/T)*product))/pair
        analytic_inner=model.k_TST_inv(-2.07,T)
        inner_above=float(np.sum((counts*np.exp(-model.hc_over_k*energy/T)*product)[energy>=0]))/pair
        check=dict(inner_flux_above_entrance_fraction=inner_above/thermal_inner,thermal_population_limit_cm3_s=total*thermal_inner/(total+thermal_inner),T_K=T,step_cm=step,ceiling_cm=limit,alpha300_cm=alpha300,diameter_A=diameter,
            cp_partition_relative_error=qcp/qexact-1,inner_rate_relative_error=thermal_inner/analytic_inner-1,
            bath_thermal_relative_residual=thermal_defect,states=len(energy),kind=kind)
        local=[] if previous is None else previous['rows']
        for P in ((1e3,1e5,1e7) if kind=='fast-bath' else (0.,.001,.01,.1,1.,10.)):
            if any(r['P_atm']==P for r in local):continue
            start=time.perf_counter()
            equation=ChemicalMasterEquation((states,),chemical.generator+P*matrix,chemical.sink_rates,T)
            solution=equation.stationary(source_vector)
            closure=abs(sum(solution.sink_flux.values())/total-1)
            # First-arrival stabilization: E below BOTH open reaction thresholds.
            transient=energy>=min(0.,ts)
            selected=np.flatnonzero(transient);bound=np.flatnonzero(~transient)
            restricted=equation.generator[selected][:,selected]
            stabilization=np.asarray((P*matrix)[bound][:,selected].sum(axis=0)).ravel()
            measure=StateMeasure('CP-open',energy[selected],np.full(len(selected),step),np.log(counts[selected]),states.reference,states.sectors)
            sinks={'return':back[selected],'products':product[selected],'stabilized':stabilization}
            first=ChemicalMasterEquation((measure,),restricted,sinks,T).stationary(source_vector[selected])
            local.append(dict(T_K=T,P_atm=P,kind=kind,step_cm=step,ceiling_cm=limit,alpha300_cm=alpha300,
                diameter_A=diameter,capture_cm3_s=total,eventual_products_cm3_s=solution.sink_flux['products'],
                first_arrival={key:float(value) for key,value in first.sink_flux.items()},
                population_residual=solution.relative_residual,first_arrival_residual=first.relative_residual,
                flux_closure=closure,formal_fast_bath_test=kind=='fast-bath',elapsed_s=time.perf_counter()-start))
        target.write_text(json.dumps(dict(check=check,rows=local),indent=2)+'\n')
        rows.extend(local);checks.append(check)
        print('PRESSURE',name,'capture',total,'product(P=0,1)',local[0]['eventual_products_cm3_s'],local[min(4,len(local)-1)]['eventual_products_cm3_s'],flush=True)
    report=dict(temperature_pressure_rows=rows,checks=checks,bath='N2',
        collision_model='hard-sphere collision frequency; complete bin-integrated exponential-down kernel',
        baseline_alpha_cm='200*(T/300)^0.85',baseline_collision_diameter_A=4.5,
        pressure_atm=[0,.001,.01,.1,1,10],thresholds_kcal_mol=dict(CP=-3.51,TS=-2.07),
        flux_scope='E,J microvariational outer flux; J summed only after surface selection; fragment harmonic spectra convolved once',
        stabilization='first arrival below both reaction thresholds; subsequent thermal reactivation retained only in eventual-product solve',
        electronic_calculations=0,pressure_model_empirically_calibrated=False)
    (out/'pressure_results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=['capture','capture-EJ','pressure'],required=True)
    parser.add_argument('--power',type=int,default=10)
    args=parser.parse_args()
    host=subprocess.check_output(['hostname'],text=True).strip()
    if host not in ('Mac-2.homenet.telecomitalia.it','oracle.sns.it'):raise SystemExit('verified compute host required')
    args.output.mkdir(exist_ok=True,parents=True)
    (args.output/'host.json').write_text(json.dumps(dict(hostname=host,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    if args.stage in ('capture','capture-EJ'):capture(args.source,args.output,args.power,args.stage=='capture-EJ')
    else:pressure(args.source,args.output,args.power)
