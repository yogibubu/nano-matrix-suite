"""Finite remote replay of wide-domain coordinate and analytic-field audits."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, subprocess, sys


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific replay only')
    root = Path(os.environ['IA_CAMPAIGN_ROOT']); out = root/'global_angular_chart'; rows = []
    scripts = ['fit_damped_periodic_surface.py', 'prepare_moving_angular_path.py', 'audit_global_chart_jets.py',
               'transport_accepted_bath.py', 'generate_analytic_transport_samples.py', 'fit_transported_bath_surrogate.py']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    provenance = dict(scripts={s:hashlib.sha256((root/s).read_bytes()).hexdigest() for s in scripts},
        numerical_owners={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'runtime_periodic'/'matrix_dvr').glob('*.py')},
        new_QM=0, final_DeltaVib_ready=False)
    (out/('wide_domain_replay_plan_'+stamp+'.json')).write_text(json.dumps(provenance, indent=2)+'\n')
    def save():
        path = out/'wide_domain_replay_status.json'; temp = path.with_suffix('.tmp')
        value = json.dumps(dict(stages=rows, provenance=provenance, new_QM=0, final_DeltaVib_ready=False), indent=2)+'\n'
        temp.write_text(value); temp.replace(path)
        (out/('wide_domain_replay_status_'+stamp+'.json')).write_text(value)
    for script in scripts:
        row = dict(script=script, stage='running', started_utc=datetime.now(timezone.utc).isoformat()); rows.append(row); save()
        with (root/('wide_'+script[:-3]+'.log')).open('w') as stream:
            result = subprocess.run([sys.executable, str(root/script)], env=os.environ.copy(), cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        row.update(stage='complete' if result.returncode == 0 else 'failed', returncode=result.returncode, finished_utc=datetime.now(timezone.utc).isoformat()); save()
        if result.returncode: raise RuntimeError('Scientific replay failed: '+script)


if __name__ == '__main__': main()
