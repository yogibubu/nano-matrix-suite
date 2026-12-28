"""Resume paired selected-space window cascades at a fixed property partition.

This controls selected-space sensitivity. It never certifies the global
virtual-partner partition and stops on poles, resource limits or failed checks.
"""
import argparse
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import sys
from requalify_cascade import atomic,sha


def observable_checks(comparison, tolerance):
    """Require spectral, branching, rate, photon and time stability together."""
    if len(comparison['models'])!=2:return False
    values=[]
    for m in comparison['models']:
        values.extend([m['photon_profile_tv'],m['maximum_branching_tv'],
            m['cold_rates']['relative_l1'],m['hot_rates']['relative_l1'],
            abs(m['resolved_photons_per_preparation']['relative_change']),
            abs(m['mean_time_until_terminal_or_unresolved_s']['relative_change'])])
    return all(0<=v<=tolerance for v in values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--centers-cm',type=float,nargs='+',required=True)
    p.add_argument('--half-width-cm',type=float,default=100.)
    p.add_argument('--residual-tolerances-cm',type=float,nargs=2,default=(1.,.1))
    p.add_argument('--observable-tolerance',type=float,default=.005)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--maximum-workspace-mib',type=float,default=65536.)
    p.add_argument('--reuse-parts',type=Path)
    p.add_argument('--resume-root-directory',type=Path)
    p.add_argument('--seed-reference-support',action='store_true')
    p.add_argument('--additions-per-iteration',type=int,default=32)
    p.add_argument('--selection-workspace-mib',type=float,default=512.)
    a=p.parse_args()
    if a.additions_per_iteration<1 or a.selection_workspace_mib<=0:
        raise ValueError('Positive selection resources required')
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if not (0<a.residual_tolerances_cm[1]<a.residual_tolerances_cm[0] and 0<a.observable_tolerance<1
            and a.half_width_cm>0 and min(a.centers_cm)>a.half_width_cm and a.workers>0):
        raise ValueError('Ordered positive residual tolerances and valid windows are required')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    folder=Path(__file__).parent
    paths=[a.case/'field.npz',a.case/'dipole.npz',a.model/'reference.npz',Path(__file__),
        *[folder/name for name in ('audit_energy_window_subspace.py','run_selected_window_cascade.py',
          'compare_selected_window_cascades.py','replay_verified_cascade.py')]]
    config=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        files={str(f.resolve()):sha(f) for f in paths},scope=__doc__)
    config=json.loads(json.dumps(config))
    if (a.output/'inputs.json').exists():
        if json.loads((a.output/'inputs.json').read_text())!=config:raise ValueError('Continuation inputs changed')
    else:atomic(a.output/'inputs.json',config)
    def run(name,arguments,log):
        with log.open('a') as stream:
            try:
                subprocess.run([sys.executable,'-u',str(folder/name),*map(str,arguments)],
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,check=True)
            except subprocess.CalledProcessError as error:
                atomic(a.output/'status.json',dict(phase='continuation-stopped',step=name,
                    exit_code=error.returncode,completed_work_preserved=True))
                raise
    reuse=a.reuse_parts
    previous_roots=None
    for center in a.centers_cm:
        directory=a.output/f'window_{center:g}';directory.mkdir(exist_ok=True)
        targets=[]
        for label,tolerance in zip(('coarse','fine'),a.residual_tolerances_cm):
            atomic(a.output/'status.json',dict(phase='selected-window',center_cm=center,selection=label))
            certificate=directory/f'{label}.json'
            if not certificate.exists():
                seed=previous_roots
                if a.resume_root_directory is not None:
                    candidate=a.resume_root_directory/f'window_{center:g}'/f'{label}.roots.npz'
                    if candidate.exists():seed=candidate
                extra=['--resume-roots',seed] if seed is not None else []
                if a.seed_reference_support:extra+=['--seed-reference-support']
                run('audit_energy_window_subspace.py',['--model',a.model,'--output',certificate,
                    '--compute-host',a.compute_host,'--ceiling-cm',center+a.half_width_cm,
                    '--padding-cm',1000,'--adaptive','--graph-selected','--residual-tolerance-cm',tolerance,
                    '--additions-per-iteration',a.additions_per_iteration,
                    '--selection-workspace-mib',a.selection_workspace_mib,*extra],
                    directory/f'{label}_selection.log')
            record=json.loads(certificate.read_text())
            if (not record['adaptive']['converged'] or record['adaptive']['maximum_residual_cm']>tolerance
                    or record['adaptive']['maximum_energy_error_cm']>tolerance):
                atomic(a.output/'status.json',dict(phase='eigenpair-target-not-reached',center_cm=center,selection=label))
                raise ValueError('Selected eigenpair tolerance or full-reference root matching not achieved')
            previous_roots=certificate.with_suffix('.roots.npz')
            target=directory/label;targets.append(target)
            arguments=['--case',a.case,'--model',a.model,'--roots',certificate.with_suffix('.roots.npz'),
                '--output',target,'--compute-host',a.compute_host,'--window-cm',center-a.half_width_cm,center+a.half_width_cm,
                '--workers',a.workers,'--maximum-workspace-mib',a.maximum_workspace_mib,
                '--virtual-support-policy','fixed-reference']
            if reuse is not None:arguments+=['--reuse-parts',reuse]
            run('run_selected_window_cascade.py',arguments,directory/f'{label}_cascade.log')
            reuse=target
        comparison=directory/'comparison.json'
        run('compare_selected_window_cascades.py',['--coarse',targets[0],'--fine',targets[1],
            '--output',comparison,'--compute-host',a.compute_host],directory/'comparison.log')
        passed=observable_checks(json.loads(comparison.read_text()),a.observable_tolerance)
        atomic(directory/'selection_qualification.json',dict(selected_space_stable=passed,
            observable_tolerance=a.observable_tolerance,virtual_partition_qualified=False))
        if not passed:
            atomic(a.output/'status.json',dict(phase='observable-target-not-reached',center_cm=center))
            raise ValueError('Observable sensitivity exceeds the declared tolerance')
        for path,digest in config['files'].items():
            if sha(Path(path))!=digest:raise ValueError('Continuation input changed')
        atomic(a.output/'status.json',dict(phase='window-complete',center_cm=center,selected_space_stable=True,
            virtual_partition_qualified=False))
    atomic(a.output/'status.json',dict(phase='all-requested-fixed-reference-windows-complete',
        selected_space_stable=True,virtual_partition_qualified=False))


if __name__=='__main__':main()
