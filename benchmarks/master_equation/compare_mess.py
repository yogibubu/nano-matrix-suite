"""Compare unmodified MESS and shared-state chemical modes on identical inputs.

Run only on verified Mac Studio. The independently constructed analytic DOS,
CRP and pair-normalized collisions are compared against MESS's saved full
kinetic matrix before rates and timings are accepted. No fitted rate scaling.
Legacy reference unit constants are read from its source and recorded.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_constants(source):
    text=(source/'src/libmess/units.cc').read_text()
    return {name:float(re.search(r'Phys_const::'+name+r'\s*=\s*([\d.eE+-]+)',text).group(1))
            for name in ('kelv','incm','herz','amu','angstrom','bar')}


def legacy_collision(constants,temperature,pressure_bar):
    u=constants;temp=temperature*u['kelv'];epsilon=200*u['incm']
    t=temp/epsilon
    omega=1.16145/t**.14874+.52487*math.exp(-.7732*t)+2.16178*math.exp(-2.437887*t)
    return math.sqrt(8*math.pi/(u['amu']/(1/49+1/28)))*(4*u['angstrom'])**2/math.sqrt(temp)*omega*pressure_bar*u['bar']/u['herz']


def make_case(folder,wells,n,temperature,pressure_bar,constants):
    folder.mkdir(parents=True,exist_ok=True)
    for name,scale,power in [('dos_A',1.,1),('dos_B',2.,1),('nos_outer',1e-12,1),('nos_inner',1e-11,1)]:
        (folder/(name+'.dat')).write_text('0 0\n'+''.join(
            f'{e} {scale*(e/100)**power:.17g}\n' for e in range(1,20001)))
    reference=math.floor((1000+20*temperature*constants['kelv']/constants['incm'])+.5)
    step=reference/(n-.5)
    ratio=step/(temperature*constants['kelv']/constants['incm'])
    header=f'''TemperatureList[K] {temperature:.17g}
PressureList[bar] {pressure_bar:.17g}
EnergyStepOverTemperature {ratio:.17g}
ExcessEnergyOverTemperature 20
ModelEnergyLimit[1/cm] 20000
CalculationMethod direct
OutPrecision 10
LogPrecision 6
EigenvalueOutput eigenvalues.out
Model
 EnergyRelaxation
  Exponential
   Factor[1/cm] 200
   Power 0
   ExponentCutoff 100
  End
 CollisionFrequency
  LennardJones
   Epsilons[1/cm] 200 200
   Sigmas[angstrom] 4 4
   Masses[amu] 49 28
  End
'''
    body=''
    for name in ('A','B')[:wells]:
        body+=f''' Well {name}
  Species
   Read
    Mass[amu] 49
    EnergyUnits 1/cm
    GroundStateThreshold 1e-30
    File dos_{name}.dat
   End
 End
 Bimolecular P_{name}
  Dummy
 Barrier TS_{name} {name} P_{name}
  Read
   Mass[amu] 49
   EnergyUnits 1/cm
   GroundEnergy[1/cm] 1000
   GroundStateThreshold 1e-30
   File nos_outer.dat
  End
'''
    if wells==2:
        body+=''' Barrier TS_AB A B
  Read
   Mass[amu] 49
   EnergyUnits 1/cm
   GroundEnergy[1/cm] 700
   GroundStateThreshold 1e-30
   File nos_inner.dat
  End
'''
    text=header+body+'End\n'
    (folder/'timed.inp').write_text(text)
    (folder/'validation.inp').write_text('SaveKineticMatrix kinetic.dat\n'+text)
    return reference,step


def ours(wells,n,temperature,pressure_bar,reference,step,constants):
    import numpy as np
    from matrix_kinetics.master_equation import (StateMeasure,PairNormalizedExponentialOperator,
        MasterEquationBuilder,BathCoupledEquation)
    from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K,C_CM_S
    # Exact unit mapping, not a fitted kinetic correction. MESS's constants
    # predate current SI; the dimensionless beta*E and CRP frequencies must agree.
    internal_T=HC_OVER_KB_CM_K*temperature*constants['kelv']/constants['incm']
    conversion=constants['incm']/(2*math.pi*constants['herz'])
    energy=reference-np.arange(n)*step
    blocks=[StateMeasure(name,energy,np.full(n,step),np.log(factor*(energy/100)*step),
                         'common separated zero',('SAM','rotation'))
            for name,factor in zip(('A','B')[:wells],(1,2))]
    builder=MasterEquationBuilder(blocks,internal_T)
    outer=1e-12*(np.maximum(energy-1000,0)/100)
    for block,factor in zip(blocks,(1,2)):
        builder.add_sink(block.well,'P_'+block.well,conversion*outer/(factor*(energy/100)))
    if wells==2:
        inner=1e-11*(np.maximum(energy-700,0)/100)
        builder.add_isomerization('A','B',np.arange(n),np.arange(n),inner*conversion/C_CM_S)
    frequency=legacy_collision(constants,temperature,pressure_bar)
    baths=[(block.well,PairNormalizedExponentialOperator(block,internal_T,200,frequency)) for block in blocks]
    model=BathCoupledEquation(builder.build(),baths)
    reduction=model.chemical_modes()
    if not reduction.valid:
        raise RuntimeError(reduction.reason+': residual '+str(reduction.eigen_residual))
    return model,reduction,internal_T,frequency


def load_reference_matrix(path,constants):
    import numpy as np
    with path.open() as stream:
        stream.readline();n=int(stream.readline());data=np.loadtxt(stream)
    result=np.zeros((n,n))
    i,j=data[:,:2].astype(int).T;result[i,j]=data[:,2]/constants['herz'];result[j,i]=result[i,j]
    return result


def rate_table(path):
    text=path.read_text()
    sections=re.split(r'Temperature = [^\n]+Pressure = [^\n]+\n',text)
    if len(sections)<2:
        raise ValueError('MESS pressure-dependent rate table missing')
    lines=sections[1].splitlines();header=None;rows={}
    for line in lines:
        fields=line.split()
        if fields and fields[0]=='From\\To':
            header=fields[1:];continue
        if header is not None:
            if not fields:
                if rows: break
                continue
            if len(fields)!=len(header)+1:
                break
            rows[fields[0]]={name:float(value) for name,value in zip(header,fields[1:]) if value!='***'}
    if not rows:
        raise ValueError('MESS rate table unreadable')
    return rows


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
    import numpy as np
    from threadpoolctl import threadpool_limits,threadpool_info
    from matrix_kinetics.master_equation import equilibrium_population,canonicalize_mode_rates
    source=root/'reference/MESS';build=root/'reference/mess-portable-build'
    executable=build/'build/mess';constants=read_constants(source)
    identity=json.loads((build/'identity.json').read_text())
    if digest(executable)!=identity['executable_sha256']:
        raise RuntimeError('reference executable identity changed')
    environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    output=root/'qualification/mess_cases_canonical';output.mkdir(exist_ok=True)
    cases=[(1,128,300.,1e-9),(1,512,300.,1e-9),(1,1024,300.,1e-9),(1,2048,300.,1e-9),
           (2,64,300.,1e-9),(2,256,300.,1e-9),(2,512,300.,1e-9),(2,1024,300.,1e-9),
           (1,128,200.,1e-7),(2,64,500.,1e-7)]
    records=[]
    with threadpool_limits(limits=1):
        libraries=threadpool_info()
        for wells,n,temperature,pressure in cases:
            folder=output/f'{wells}w_{n}e_{int(temperature)}K_{pressure:g}bar'
            reference,step=make_case(folder,wells,n,temperature,pressure,constants)
            def run_reference(name):
                with (folder/(name+'.console')).open('w') as log:
                    subprocess.run([str(executable),name+'.inp'],cwd=folder,env=environment,
                        stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
            run_reference('validation')
            matrix=load_reference_matrix(folder/'kinetic.dat',constants)
            if matrix.shape!=(wells*n,wells*n):
                raise ValueError(('reference domain differs',matrix.shape,wells*n))
            model,result,internal_T,frequency=ours(wells,n,temperature,pressure,reference,step,constants)
            pi=equilibrium_population(model.blocks,internal_T);rootpi=np.sqrt(pi)
            error=0
            for i in range(wells*n):
                basis=np.zeros(wells*n);basis[i]=rootpi[i]
                column=-(model.generator@basis)/rootpi
                error=max(error,float(np.max(abs(column-matrix[:,i]))))
            relative_matrix=error/float(max(matrix.diagonal()))
            reference_rates=rate_table(folder/'validation.out')
            thermal_cm=temperature*constants['kelv']/constants['incm']
            canonical=canonicalize_mode_rates(result,model.blocks,internal_T,
                [math.log(factor*thermal_cm**2/100) for factor in (1,2)[:wells]],
                energy_reference='common separated zero')
            differences=[];our_rates={}
            for i,block in enumerate(model.blocks):
                name=block.well
                row={other.well:float(canonical.rates_s1[j,i]) for j,other in enumerate(model.blocks) if j!=i}
                row.update({sink:float(values[i]) for sink,values in canonical.product_rates_s1.items()})
                row['Loss']=float(-canonical.rates_s1[i,i]);our_rates[name]=row
                for target,value in row.items():
                    ref=reference_rates[name][name if target=='Loss' else target]
                    if abs(value)>1e-14 or abs(ref)>1e-14:
                        differences.append(abs(value-ref)/max(abs(value),abs(ref)))
            difference=max(differences)
            if relative_matrix>1e-9 or difference>1e-4:
                raise AssertionError((folder.name,relative_matrix,difference,our_rates,reference_rates))
            timings={'ours':[],'mess':[]}
            for repetition in range(4):
                for owner in (('ours','mess') if repetition%2==0 else ('mess','ours')):
                    start=time.perf_counter()
                    if owner=='ours':
                        ours(wells,n,temperature,pressure,reference,step,constants)
                    else:
                        run_reference('timed')
                    if repetition:
                        timings[owner].append(time.perf_counter()-start)
            spectrum=json.loads(subprocess.check_output([str(build/'build/mess_spectrum_reference'),
                str(folder/'kinetic.dat'),str(wells)],env=environment,text=True))
            decay_difference=float(np.max(abs(-result.eigenvalues_s1[:wells]/spectrum['decay_s1']-1)))
            if decay_difference>1e-5:
                raise AssertionError(('reference eigenmode disagreement',decay_difference))
            core_times=[]
            for _ in range(3):
                run_reference('timed')
                match=re.search(r'MasterEquation::direct_diagonalization_method:.*?cpu time\[sec\] = ([\d.eE+-]+)',
                                (folder/'timed.log').read_text())
                core_times.append(float(match.group(1)))
            record=dict(wells=wells,states=wells*n,temperature_K=temperature,pressure_bar=pressure,
                internal_temperature_unit_mapping_K=internal_T,energy_step_cm=step,energy_reference_cm=reference,
                collision_frequency_s1=frequency,kinetic_matrix_maximum_relative_difference=relative_matrix,
                maximum_rate_relative_difference=difference,grain_to_canonical_factors=canonical.grain_to_canonical_factors.tolist(),our_rates_s1=our_rates,reference_rates_s1=reference_rates,
                timings_s=timings,ours_median_s=float(np.median(timings['ours'])),
                mess_process_median_s=float(np.median(timings['mess'])),
                mess_core_cpu_median_s=float(np.median(core_times)),mess_spectrum=spectrum,
                decay_relative_difference=decay_difference,
                request_sha256=digest(folder/'timed.inp'),reference_matrix_sha256=digest(folder/'kinetic.dat'))
            record['process_speedup']=record['mess_process_median_s']/record['ours_median_s']
            record['mess_core_cpu_over_ours_wall']=record['mess_core_cpu_median_s']/record['ours_median_s']
            record['mess_spectrum_over_ours_full_reduction']=spectrum['median_s']/record['ours_median_s']
            records.append(record);print(json.dumps(record),flush=True)
            report=dict(host=platform.node(),reference=identity,reference_units=constants,
                numerical_libraries=libraries,rows=records,
                implementation_sha256={p.name:digest(p) for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},
                driver_sha256=digest(__file__),
                scope='Independent analytic DOS/CRP and default MESS pair-normalized full-domain collision assembly. Reference legacy unit constants explicitly mapped, not fitted. One numerical thread each. MESS timings include process startup, parsing, complete calculation and standard reports, with kinetic-matrix export disabled. Our in-process timings include state/operator construction and checked chemical reduction; startup/I/O differ and process speedup is not a pure eigensolver speedup. Additional unmodified MESS full-spectrum solver timings exclude input/output; original direct-method CPU timings exclude process startup. Synthetic numerical validation, not molecular accuracy.')
            (root/'qualification/mess.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
