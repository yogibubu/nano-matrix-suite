"""Run the qualified-field conditional UV comparison on an authorized host."""
from pathlib import Path
import argparse,hashlib,json,platform,subprocess,sys,time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','diagonal-directory','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--samples',type=int,default=64);p.add_argument('--workers',type=int,default=12)
    p.add_argument('--continuation',type=Path);p.add_argument('--cold-packet-reference',type=Path)
    p.add_argument('--stratify',action='store_true');p.add_argument('--rate-grid-points',type=int,default=31)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    if a.stratify and a.cold_packet_reference is None:p.error('--stratify requires a qualified --cold-packet-reference')
    validation=json.loads((a.diagonal_directory/'cold_reference_validation.json').read_text())
    if validation['maximum_diagonal_difference_from_frozen_reference_cm']>1e-6 or not validation['metric_retained']:
        raise ValueError('frozen acquired-field consistency gate failed')
    start=time.time();a.output.mkdir(parents=True,exist_ok=True);scripts=Path(__file__).resolve().parent
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        [a.inputs/'field.npz',a.inputs/'dipole.npz',a.inputs/'reference.npz',a.diagonal_directory/'quadratic_occupation.npz',
         scripts/'prepare_uv_statistical_field.py',scripts/'compare_uv_conditional_polyads.py',scripts/'compare_uv_collision_gates.py',
         scripts/'continued_operators.py',scripts/'local_occupation_continuation.py',scripts/'boundary_anchored_statistical_tail.py',
         *([a.continuation] if a.continuation else []),*([a.cold_packet_reference] if a.cold_packet_reference else [])]}
    request=dict(host=platform.node(),samples=a.samples,workers=a.workers,source_sha256=hashes,
        cold_reference_validation=validation,stratify=a.stratify,rate_grid_points=a.rate_grid_points,new_electronic_jobs=0)
    saved=a.output/'request.json'
    if saved.exists() and json.loads(saved.read_text())['source_sha256']!=hashes:raise ValueError('resumed UV comparison inputs changed')
    saved.write_text(json.dumps(request,indent=2)+'\n')
    commands=[['compare_uv_conditional_polyads.py','--inputs',str(a.inputs),'--diagonal',str(a.diagonal_directory/'quadratic_occupation.npz'),
        '--output',str(a.output/'profiles'),'--energies-cm','0','10000','20000','30000','42000','53000',
        '--samples',str(a.samples),'--workers',str(a.workers),'--packet-quanta','3'],
        ['compare_uv_collision_gates.py','--inputs',str(a.inputs),'--diagonal',str(a.diagonal_directory/'quadratic_occupation.npz'),
         '--profiles',str(a.output/'profiles'),'--output',str(a.output/'collisions')]]
    if a.continuation:
        for command in commands:command.extend(['--continuation',str(a.continuation)])
    if a.cold_packet_reference:commands[0].extend(['--cold-packet-reference',str(a.cold_packet_reference)])
    if a.stratify:commands[0].append('--stratify')
    commands[1].extend(['--rate-grid-points',str(a.rate_grid_points)])
    for command in commands:
        stage=command[0];(a.output/'progress.json').write_text(json.dumps(dict(stage=stage,elapsed_seconds=time.time()-start)))
        with (a.output/(stage+'.log')).open('a') as log:
            subprocess.run([sys.executable,str(scripts/stage),*command[1:],'--compute-host',a.compute_host],stdout=log,stderr=subprocess.STDOUT,check=True)
    (a.output/'progress.json').write_text(json.dumps(dict(stage='complete conditional comparison',elapsed_seconds=time.time()-start,
        scope='Qualification and model limitations remain those stated in the child reports. Collision calibration is not independent validation.')))


if __name__=='__main__':main()
