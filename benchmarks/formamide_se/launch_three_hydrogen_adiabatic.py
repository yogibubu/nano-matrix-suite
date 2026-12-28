"""Launch the fixed approved numerical grid/isotope campaign, never QM."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']);BASE=ROOT/'DVR_three_H';OUT=BASE/'adiabatic_3D'

def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote launch only')
    bathhash=hashlib.sha256((OUT/'bath_model.json').read_bytes()).hexdigest()
    qualification=json.loads((OUT/'fixed_bath_qualification.json').read_text())
    if not qualification['passed']:raise ValueError('Unqualified mixed contraction')
    for label in ('parent','13C','15N','D_syn','D_anti'):
        zpath=OUT/f'ZPE_{label}.json';model=json.loads(zpath.read_text())
        if not model['qualified']:raise ValueError('Unqualified ZPE')
        if model.get('bath_model_sha256',bathhash)!=bathhash:raise ValueError('Changed ZPE response model')
        if 'bath_model_sha256' not in model:
            model['bath_model_sha256']=bathhash;zpath.write_text(json.dumps(model,indent=2)+'\n')
    launched=[];waiting=[]
    for case in ('Sbig_k2','Sbig_k3','Sbig_k4','Ssmall_k2','Ssmall_k3','Ssmall_k4'):
        status=json.loads((OUT/'native'/case/'status.json').read_text())
        if status['stage']!='native_geometry_complete':waiting.append(case);continue
        for label in ('parent','13C','15N','D_syn','D_anti'):
            folder=OUT/'isotopes'/label/case;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'launch.json').exists():continue
            request=dict(schema='matrix.fam.mapped_isotope_request.v1',source_case=f'adiabatic_3D/native/{case}',
                output_directory=f'adiabatic_3D/isotopes/{label}/{case}',isotopologue=label,
                adiabatic_response=True,bath_model_sha256=bathhash,retained_states=[80,120])
            req=folder/'request.json';req.write_text(json.dumps(request,indent=2)+'\n')
            env=os.environ.copy();env.update(FAM_ISOTOPE_REQUEST=str(req),FAM_RUNTIME_OVERLAY=str(ROOT/'runtime_adiabatic_3D_20261025_v5'),
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
            with (folder/'worker.log').open('w') as log:
                process=subprocess.Popen([sys.executable,str(ROOT/'run_mapped_isotope_dvr.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record=dict(pid=process.pid,case=case,isotopologue=label,new_QM_jobs=0)
            (folder/'launch.json').write_text(json.dumps(record,indent=2)+'\n');launched.append(record)
    print(json.dumps(dict(launched=launched,waiting_native_grids=waiting)),flush=True)

if __name__=='__main__':main()
