"""Finite, restartable pressure study from qualified saved capture arrays.

The public BANE-N owner performs every population calculation. This driver
only replaces an explicitly identified entrance, declares the bath/sensitivity
cases, and records exact inputs, timings and whole-process peak memory.
"""
import argparse,copy,hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','reference-coarse','capture','capture-pilot-level','boundary-capture','internal','internal-coarse','model','qualification','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--host',required=True);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--case',action='append')
    parser.add_argument('--boundary-name',default='boundary25')
    parser.add_argument('--pilot-name',default='boundary20_p12')
    a=parser.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():raise ValueError('verified remote compute host required')
    if not 1<=a.workers<=3:raise ValueError('finite study permits one to three single-thread processes')
    from matrix_architect.capture_protocol import load_qualified_capture_field
    from matrix_kinetics.master_equation.capture_matching import replace_resolved_entrance
    field,q=load_qualified_capture_field(a.model,a.qualification)
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    def assemble(reference,capture,internal):
        req=json.loads(reference.read_text());record=json.loads((capture/'result.json').read_text())
        if record['potential_id']!=field.potential_id:raise ValueError('capture and qualified interaction identities differ')
        z=np.load(capture/'resolved.npz');counts=np.load(internal)['counts'];de=float(req['wells'][0]['width_cm'][0])
        return replace_resolved_entrance(req,z['energy_cm'],z['j'],z['crp'],np.arange(len(counts))*de,counts,
            provenance=dict(potential_id=field.potential_id,capture_sha256=digest(capture/'resolved.npz'),
                electronic_field_qualification_sha256=digest(a.qualification),internal_counts_sha256=digest(internal),
                energy_zero='separated frozen-fragment interaction zero plus independent nonrotational excitation energies; common separated rovibronic ground at zero',
                source_reference_request_sha256=digest(reference),
                reaction_domain_partition=record.get('domain_partition'),
                coordinate_provenance=record.get('coordinate_provenance'),
                capture_request_sha256=record.get('request_sha256')))
    base=assemble(a.reference,a.capture,a.internal)
    cached={'fine':base}
    specs=[dict(name='nominal',temperatures=[200.,298.,500.],pressures=[0.,100.,1e5,1e6]),
           *[dict(name='alpha'+str(alpha),alpha=alpha,temperatures=[298.,500.],pressures=[1e5,1e6])for alpha in (100,400)],
           *[dict(name='diameter'+str(d),diameter=d,temperatures=[298.,500.],pressures=[1e5])for d in (4.05,4.95)],
           dict(name='angular002',angular=.02,temperatures=[298.,500.],pressures=[1e5]),
           dict(name='grid40',source='coarse',temperatures=[200.,298.,500.],pressures=[1e5]),
           dict(name='ceiling9000',ceiling=9000.,temperatures=[200.,298.,500.],pressures=[1e5]),
           dict(name=a.boundary_name,source='boundary',temperatures=[200.,298.,500.],pressures=[1e5]),
           dict(name=a.pilot_name,source='pilot',temperatures=[200.,298.,500.],pressures=[1e5]),
           dict(name='J150',jmax=150,temperatures=[200.,298.,500.],pressures=[1e5])]
    names=[s['name'] for s in specs]
    if len(names)!=len(set(names)) or any(not name or Path(name).name!=name or name in ('.','..') for name in names):
        raise ValueError('distinct single-component study case names required')
    input_hashes={k:digest(v)for k,v in vars(a).items()if isinstance(v,Path)and v.is_file()}
    input_hashes.update({k:digest(v/'resolved.npz')for k,v in [('capture',a.capture),('capture_pilot_level',a.capture_pilot_level),('boundary_capture',a.boundary_capture)]})
    plan=dict(schema='matrix.bane.acquired_capture_pressure_study.v1',host=a.host,potential_id=field.potential_id,
        cases=specs,input_sha256=input_hashes,workers=a.workers,threads_per_worker=1,new_electronic_jobs=0,
        statistical_model='single complex; both abstraction channels and reverse escape; no irreversible stabilization sink',
        bath='declared N2 hard-sphere/exponential-down sensitivity model, not a measured complex-N2 parametrization')
    planpath=out/'plan.json'
    if planpath.exists()and json.loads(planpath.read_text())!=plan:raise ValueError('do not overwrite a different pressure-study plan')
    planpath.write_text(json.dumps(plan,indent=2)+'\n')
    paths=[]
    for spec in specs:
        source=spec.get('source','fine')
        if source not in cached:
            if source=='coarse':cached[source]=assemble(a.reference_coarse,a.capture,a.internal_coarse)
            elif source=='boundary':cached[source]=assemble(a.reference,a.boundary_capture,a.internal)
            elif source=='pilot':cached[source]=assemble(a.reference,a.capture_pilot_level,a.internal)
        req=copy.deepcopy(cached[source]);original_t=req['temperatures_K']
        req['capture']['reactant_log_partition_per_cm3']=[req['capture']['reactant_log_partition_per_cm3'][original_t.index(t)]for t in spec['temperatures']]
        req['temperatures_K']=spec['temperatures'];req['pressures_Pa']=spec['pressures']
        well=req['wells'][0];active=np.asarray(well['energy_cm'])+np.asarray(well['width_cm'])/2<=spec.get('ceiling',11980.)
        active &= np.asarray(well['J'])<=spec.get('jmax',200)
        for key in ('energy_cm','width_cm','log_counts','J'):well[key]=np.asarray(well[key])[active].tolist()
        req['capture']['crp']=np.asarray(req['capture']['crp'])[active].tolist()
        for channel in req['product_channels']:channel['crp']=np.asarray(channel['crp'])[active].tolist()
        req['bath_gases']=[dict(name='N2',mass_amu=28.0134,mole_fraction=1.)]
        req['well_bath_parameters']={well['well']:{'N2':dict(well_mass_amu=49.0289544,collision_model='hard_sphere',
            collision_diameter_angstrom=spec.get('diameter',4.5),alpha_300_cm=spec.get('alpha',200.),alpha_exponent=.8,
            energy_model='bin_integrated',angular_frequency_fraction=spec.get('angular',0.),angular_width=5.)}}
        folder=out/spec['name'];folder.mkdir(exist_ok=True)
        req['execution']=dict(workers=1,threads_per_worker=1,cpu_budget=1,independent_angular_blocks=spec.get('angular',0.)==0,
            checkpoint_directory=str((folder/'checkpoints').resolve()))
        req['mode']='numerical_diagnostic';req['qualification']={'capture_flux':dict(qualified=True,source=str(a.qualification),evidence_sha256=digest(a.qualification))}
        req['provenance'].update(capture='qualified acquired electronic interaction; resolved exposed-facet entrance',
            electronic_calibration='qualified MC-PDFT/CC radial capture; unchanged composite inner channels',
            collision_parameters=plan['bath'],bath_sensitivity_case=spec,
            angular_collision_sensitivity=spec.get('angular',0.),source_evaluations=0)
        path=folder/'request.json';encoded=json.dumps(req,separators=(',',':'))+'\n'
        if path.exists()and path.read_text()!=encoded:raise ValueError('changed finite pressure request: '+spec['name'])
        path.write_text(encoded);paths.append(path)
    if a.prepare_only:return
    def run(path):
        folder=path.parent
        owner=Path(__file__).resolve().parents[2]/'packages/matrix-kinetics/src/matrix_kinetics/master_equation'
        versions={p.name:digest(p)for p in owner.glob('*.py')}
        binding=dict(request_sha256=digest(path),implementation_sha256=versions)
        receipt=folder/'execution.json';result=folder/'result.json'
        if receipt.exists()and result.exists():
            record=json.loads(receipt.read_text())
            if all(record[k]==v for k,v in binding.items())and record['returncode']==0:return record
            raise ValueError('changed completed network computation: '+str(folder))
        environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        start=time.perf_counter()
        with (folder/'console.log').open('w')as log:
            command=['/usr/bin/time','-l',sys.executable,'-m','matrix_kinetics.bane','N',str(path),str(result)]
            completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=environment)
        elapsed=time.perf_counter()-start;text=(folder/'console.log').read_text();peak=None
        for line in text.splitlines():
            if 'maximum resident set size' in line:peak=int(line.split()[0])/(1024**2)
        record=dict(binding,wall_time_s=elapsed,peak_process_MiB=peak,returncode=completed.returncode,case=folder.name)
        receipt.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record|{'implementation_sha256':'recorded'}),flush=True)
        if completed.returncode:raise RuntimeError('network case failed: '+str(folder))
        return record
    selected=[p for p in paths if not a.case or p.parent.name in a.case]
    with ThreadPoolExecutor(max_workers=a.workers)as executor:records=list(executor.map(run,selected))
    (out/'executions.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':main()
