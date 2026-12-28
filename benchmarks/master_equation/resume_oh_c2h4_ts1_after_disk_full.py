"""Resume the finite TS1 campaign after an interrupted disk-full Hessian.

Preserves all five completed radial optimizations and the interrupted source
checkpoint. Only the incomplete Hessian is recomputed, reusing its SCF guess.
The original stationary-identity gate and finite IRC handoff remain in force.
"""
from pathlib import Path
import argparse,hashlib,json,socket
from recover_oh_c2h4_ts1 import run_job,save


def run(root):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
    root=root.resolve()
    failed=root/'saddle_seed_hessian'
    error=(failed/'launcher.log').read_text(errors='replace')
    if 'No space left on device' not in error:
        raise ValueError('This recovery requires the recorded disk-full failure')
    import shutil
    if shutil.disk_usage(root).free<100*1024**3:
        raise RuntimeError('At least 100 GiB free required before recovery')
    source=failed/'job.chk'
    profile=json.loads((root/'radial_profile.json').read_text())
    index=profile['maximum_index'];rows=profile['results']
    if index in (0,len(rows)-1):raise ValueError('Interior radial maximum required')
    x=rows[index]['coordinates_angstrom']
    plan=dict(reason='disk-full failure; completed radial nodes reused',
        checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        radial_profile_sha256=hashlib.sha256((root/'radial_profile.json').read_bytes()).hexdigest(),
        checkpoint_policy='source retained read-only; fresh output checkpoint',
        new_DVR_configurations=0,radial_optimizations_repeated=0,
        incomplete_hessian_recovery='SCF guess from interrupted source checkpoint')
    save(root/'disk_full_recovery_plan.json',plan)
    field_name='saddle_seed_hessian_disk_recovery'
    run_job(root,field_name,x,route='Guess=Read Freq=NoRaman',old_checkpoint=source)
    result=run_job(root,'TS1',x,
        route='Guess=Read Opt=(TS,ReadFC,Tight,NoEigenTest,MaxCycles=80,MaxStep=10) Freq=NoRaman',
        old_checkpoint=root/field_name/'job.chk')
    sources=json.loads((root/'sources.json').read_text())
    qualified=(result.get('imaginary_count')==1 and
        result.get('reactive_CO_overlap',0)>=.25 and result.get('CO_distance_angstrom',0)>=1.7)
    save(root/'TS1_qualification.json',dict(result,entrance_TS1_qualified=qualified,
        electronic_relative_reagents_kcal_mol=(result['total_energy_hartree']-
            sum(sources[k]['double_hybrid_total_energy_hartree'] for k in ['C2H4','OH']))*627.5094740631))
    if not qualified:raise RuntimeError('Entrance TS1 identity gate failed')
    print('QUALIFIED ENTRANCE TS1; continuing approved finite IRC',flush=True)
    from continue_oh_c2h4_ts1_irc import run as run_irc
    run_irc(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    run(p.parse_args().root)
