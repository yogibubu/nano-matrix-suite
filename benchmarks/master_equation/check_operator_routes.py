"""Replay one saved population problem through full and direct-J routes."""
import argparse,copy,json,os,socket,subprocess,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--temperature',type=float,required=True);p.add_argument('--pressure',type=float,required=True)
    p.add_argument('--host',required=True);a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():raise ValueError('verified remote host required')
    source=json.loads(a.source.read_text());i=source['temperatures_K'].index(a.temperature)
    for name in ('full','direct'):
        req=copy.deepcopy(source);req['temperatures_K']=[a.temperature];req['pressures_Pa']=[a.pressure]
        req['capture']['reactant_log_partition_per_cm3']=[source['capture']['reactant_log_partition_per_cm3'][i]]
        folder=a.output/name;folder.mkdir(parents=True,exist_ok=True)
        req['execution'].update(workers=1,threads_per_worker=1,cpu_budget=1,
            independent_angular_blocks=name=='direct',checkpoint_directory=str(folder/'checkpoints'))
        (folder/'request.json').write_text(json.dumps(req,separators=(',',':'))+'\n')
        start=time.perf_counter()
        with (folder/'console.log').open('w') as log:
            subprocess.run(['/usr/bin/time','-l',sys.executable,'-m','matrix_kinetics.bane','N',
                str(folder/'request.json'),str(folder/'result.json')],check=True,stdout=log,stderr=subprocess.STDOUT,env=os.environ)
        elapsed=time.perf_counter()-start;peak=None
        for line in (folder/'console.log').read_text().splitlines():
            if 'maximum resident set size' in line:peak=int(line.split()[0])/1024**2
        (folder/'execution.json').write_text(json.dumps(dict(wall_time_s=elapsed,peak_process_MiB=peak),indent=2)+'\n')
    print('OPERATOR ROUTES COMPLETE',flush=True)


if __name__=='__main__':main()
