"""Finite CBS, scalar-relativistic and DBOC energy acquisitions.

Molpro runs on Mac Studio; the installed CFOUR DBOC engine runs on Oracle.
Geometries are read unchanged from the preserved revDSD molecular inputs.
"""
from pathlib import Path
import argparse, hashlib, json, os, re, socket, subprocess
from run_ccsdtq_correction import geometry_from_molpro
from run_oh_ch3oh_ccsdt_cv import save


def execute(folder, text, *, cfour=False):
    from matrix_core import CalculationResources, authorize_calculation_launch
    from matrix_engines import prepare_external_qm_launch_plan
    if cfour:
        from matrix_cfour import CFOUR_SPEC as spec, run_cfour_job as runner
        executable='/home/enzo/cfour_versions/cfour_2_precompiled/bin/xcfour'
        name='ZMAT';args=();processes=1;threads=4
    else:
        from matrix_molpro import MOLPRO_SPEC as spec, run_molpro_job as runner
        executable='/usr/local/molpro/molpro_2025.4/bin/molpro'
        name='molpro.com';args=('-n','4');processes=4;threads=1
    folder.mkdir(parents=True,exist_ok=True)
    inp=folder/name;out=folder/'calculation.out';record=folder/'result.json'
    signature=hashlib.sha256(text.encode()).hexdigest()
    if record.exists():
        result=json.loads(record.read_text())
        if result['input_sha256']!=signature:raise ValueError('completed input changed')
        return result['value_hartree']
    native_output=out if cfour else folder/'molpro.out'
    cached=(native_output.exists() and
        (('The final electronic energy' in native_output.read_text()) if cfour else
         ('Molpro calculation terminated' in native_output.read_text() and
          'ERROR EXIT' not in native_output.read_text())))
    if inp.exists() and (inp.read_text()!=text or not cached):
        raise RuntimeError('unfinished job preserved: '+str(folder))
    inp.write_text(text)
    resources=CalculationResources(process_count=processes,threads_per_process=threads,
                                  memory_per_job_gb=16,concurrent_jobs=1)
    env=dict(PATH=str(Path(executable).parent)+os.pathsep+os.environ.get('PATH',''),
             OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1')
    if cfour:
        intel=Path('/opt/intel/intel_2019/compilers_and_libraries_2019.1.144/linux')
        libraries=[str(intel/'mkl/lib/intel64_lin'),str(intel/'compiler/lib/intel64_lin')]
        env['LD_LIBRARY_PATH']=':'.join(libraries+[os.environ.get('LD_LIBRARY_PATH','')])
    launch=prepare_external_qm_launch_plan(folder,spec,executable=executable,
        input_path=inp,extra_args=args,resources=resources,env=env)
    authorization=authorize_calculation_launch(launch,approved_plan_sha256=launch.sha256,
        authorized_by='User: CCSD-F12b, scalar relativistic and DBOC corrections')
    kwargs=dict(executable=executable,input_path=inp,output_path=out,
        resources=resources,env=env,extra_args=args,launch_authorization=authorization,timeout=172800)
    if not cfour:kwargs['timeout_retries']=0
    print('START',folder,flush=True)
    if not cached:
        answer=runner(folder,**kwargs)
        if answer.success is not True:raise RuntimeError(answer.message)
    if not cfour and native_output.exists():out=native_output
    content=out.read_text()
    if cfour:
        patterns=[r'Total\s+diagonal\s+Born[- ]Oppenheimer\s+correction\s*\(DBOC\)\s+is:\s*([-+0-9.DE]+)\s*a\.u\.',
                  r'Total\s+(?:diagonal\s+)?Born[- ]Oppenheimer\s+correction\s*[:=]?\s*([-+0-9.DE]+)',
                  r'(?:The\s+)?(?:total\s+)?DBOC\s*(?:is|=|:)\s*([-+0-9.DE]+)']
        found=[]
        for pattern in patterns:
            found=re.findall(pattern,content,re.I)
            if found:break
    else:
        found=re.findall(r'!\s*(?:RHF-|UHF-)?(?:U?CCSD(?:\(T\))?(?:-F12B)?)\s+(?:total\s+)?energy\s+([-+]?\d+\.\d+)',content,re.I)
    if not found:raise ValueError('requested energy/correction label absent; output preserved')
    value=float(found[-1].replace('D','E'))
    save(record,dict(value_hartree=value,input_sha256=signature,
        output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),output=str(out)))
    print('DONE',folder,value,flush=True)
    return value


def run(source,dboc):
    source=source.resolve()
    if dboc:
        if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required for installed CFOUR')
    else:
        name=subprocess.run(['scutil','--get','ComputerName'],capture_output=True,text=True,check=True).stdout.strip()
        if name!='Mac Studio di Vincenzo':raise RuntimeError('verified Mac Studio required')
    root=source/('dboc_20261104' if dboc else 'cbs_sr_isolated_20261104');root.mkdir(exist_ok=True)
    plan=dict(cases=['OH','methanol','TS'],maximum_jobs=3 if dboc else 12,
        concurrent_jobs=1,maximum_cores_per_job=4,host=socket.getfqdn(),
        CBS='paired ROHF-UCCSD-F12b/cc-pVQZ-F12 minus ROHF-UCCSD/jun-cc-pVTZ; RHF for methanol',
        scalar_relativistic='AE CCSD(T), DKH2 minus nonrelativistic, same cc-pVTZ-DK basis; UHF radicals',
        DBOC='HF/cc-pVTZ, UHF radicals, RHF methanol; default nuclear isotope masses',
        no_new_geometries=True,no_new_hessians=True)
    save(root/'plan.json',plan);values={}
    for case in plan['cases']:
        original=(source/'geometry'/f'{case}.molpro').read_text()
        rows=geometry_from_molpro(original);spin=0 if case=='methanol' else 1
        coord='\n'.join(rows)
        if dboc:
            import basis_set_exchange as bse
            folder=root/case;folder.mkdir(exist_ok=True)
            basis=bse.get_basis('cc-pVTZ',elements=[1,6,8],fmt='cfour')
            (folder/'GENBAS').write_text(basis)
            text=('Fixed revDSD geometry DBOC\n'+coord+'\n\n'
                '*CFOUR(CALC_LEVEL=SCF\nBASIS=SPECIAL\nCOORD=CARTESIAN\n'
                f'UNITS=ANGSTROM\nREF={"RHF" if spin==0 else "UHF"}\nMULT={spin+1}\n'
                'DBOC=ON\nSCF_CONV=10\nSCF_MAXCYC=200\nMEMORY_SIZE=16000000000\nMEM_UNIT=BYTE)\n\n'
                +'\n'.join(s+':cc-pVTZ' for s in [row.split()[0] for row in rows])+'\n\n')
            values[case]=dict(DBOC=execute(folder,text,cfour=True))
        else:
            header=('***,Fixed revDSD small corrections\nmemory,500,m\n'
                'symmetry,nosym\nangstrom\ngeometry={\n'+coord+'\n}\n'
                f'charge=0\nspin={spin}\n')
            basis=re.search(r'basis=\{.*?\n\}',original,re.S).group(0)
            frozen=sum(row.split()[0].upper()!='H' for row in rows)
            definitions={
                'CCSD_junTZ':basis+'\nset,dkho=0\nset,dkroll=0\nrhf\n{'+('ccsd' if spin==0 else 'uccsd')+f';core,{frozen}'+'}',
                'CCSD_F12b_QZ':'basis=cc-pVQZ-F12\nset,dkho=0\nset,dkroll=0\nrhf\n{'+('ccsd-f12b' if spin==0 else 'uccsd-f12b')+f';core,{frozen}'+'}',
                'NR':'basis=cc-pVTZ-DK\nset,dkho=0\n'+('rhf\n{ccsd(t);core,0}' if spin==0 else 'uhf\n{uccsd(t);core,0}'),
                'DKH2':'basis=cc-pVTZ-DK\nset,dkho=2\n'+('rhf\n{ccsd(t);core,0}' if spin==0 else 'uhf\n{uccsd(t);core,0}')}
            values[case]={}
            for variant,body in definitions.items():
                folder=root/case/variant
                private=f'file,2,{folder}/correction.wfu,new\n'
                values[case][variant]=execute(root/case/variant,
                    header.replace('symmetry,nosym',private+'symmetry,nosym')+body+'\nnm_value=energy\nshow,nm_value\n')
        save(root/'status.json',dict(stage='running',values=values))
    factor=2625.4996394799
    def barrier(key):return (values['TS'][key]-values['OH'][key]-values['methanol'][key])*factor
    corrections=({'DBOC_kj_mol':barrier('DBOC')} if dboc else
        {'CBS_CCSD_kj_mol':barrier('CCSD_F12b_QZ')-barrier('CCSD_junTZ'),
         'scalar_relativistic_kj_mol':barrier('DKH2')-barrier('NR')})
    result=dict(stage='completed',values=values,corrections=corrections)
    save(root/'comparison.json',result);save(root/'status.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--dboc',action='store_true')
    a=p.parse_args();run(a.source,a.dboc)
