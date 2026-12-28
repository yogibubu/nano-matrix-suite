"""Copy completed remote nuclear checkpoints and observables; I/O only."""
from pathlib import Path
import argparse,json,shlex,subprocess,time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',required=True);parser.add_argument('--remote-root',required=True)
    parser.add_argument('--destination',type=Path,required=True);args=parser.parse_args()
    dest=args.destination.resolve();dest.mkdir(parents=True,exist_ok=True);copied={}
    def read(name):
        return json.loads(subprocess.check_output(['ssh',args.host,'cat -- '+shlex.quote(args.remote_root+'/'+name)],stderr=subprocess.PIPE,timeout=60))
    def copy(relative,directory=False):
        local=dest/relative;local.parent.mkdir(parents=True,exist_ok=True)
        if directory:local.mkdir(exist_ok=True)
        suffix='/' if directory else ''
        subprocess.run(['rsync','-a',args.host+':'+args.remote_root+'/'+relative+suffix,str(local)+suffix],check=True,stderr=subprocess.PIPE,timeout=1800)
    batch=read('isotope_batch_config.json');labels=['pilot','parent_P6',*batch['labels']]
    for directory in ('runtime_periodic','runtime_native_curvature','runtime_variational','measured_field_fit','source_snapshots'):
        copy(directory,directory=True)
    started=time.monotonic()
    while time.monotonic()-started<24*3600:
        terminal=[]
        for label in labels:
            try:
                config=read(label+'_config.json');env=config['environment'];status=read(label+'_status.json')
                for name in ('config','request','status'):copy(label+'_'+name+'.json')
                folder=env['IA_ODD_OUTPUT']+'/'+config['case'];cutoff=max(map(int,env['IA_ODD_CUTOFFS'].split(',')))
                result=folder+f'/Q{cutoff}_result.json'
                subprocess.check_call(['ssh',args.host,'test -f '+shlex.quote(args.remote_root+'/'+result)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=60)
                phase='hybrid' if status['stage']=='parent_pilot_complete' else 'nuclear'
                if copied.get(label)!=phase:
                    copy(folder,directory=True)
                    if phase=='hybrid':
                        cache=env.get('IA_OBSERVABLE_CACHE_NAME',env['IA_OBSERVABLE_GRID'])
                        copy('eckart_physical_mean_bath/observable_fields/'+cache,directory=True)
                    copied[label]=phase;print('backed_up',label,phase,flush=True)
                terminal.append(phase=='hybrid' or status['stage']=='pilot_failed')
            except Exception:
                terminal.append(False)
        (dest/'backup_status.json').write_text(json.dumps(dict(copied=copied,updated_unix=time.time(),operation='File transfer only'),indent=2)+'\n')
        if all(terminal):return
        time.sleep(60)
    raise RuntimeError('Nuclear backup time window expired; remote checkpoints retained')


if __name__=='__main__':main()
