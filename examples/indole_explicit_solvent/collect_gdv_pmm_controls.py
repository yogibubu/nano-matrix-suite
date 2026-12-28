#!/usr/bin/env python3
"""Transfer completed remote GDV-PMM controls and reduce twelve scalar errors.

This laptop-side collector runs no electronic, matrix or trajectory calculation.
It terminates when every predeclared control has arrived, or on backend failure.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('configuration', type=Path)
    p.add_argument('--once', action='store_true')
    args = p.parse_args(); config = json.loads(args.configuration.read_text())
    root = Path(config['output']); root.mkdir(parents=True, exist_ok=True)
    while True:
        rows, status = [], []
        for source in config['sources']:
            script = f'''from pathlib import Path
import json
root=Path({source['directory']!r})
p=root/'direct_control_results.json'
log=(root/'controls'/'controls.log').read_text()
print(json.dumps(dict(results=json.loads(p.read_text()) if p.exists() else [],
                     completed=log.count('Normal termination'),
                     backend_failed='Error termination' in log)))
'''
            r = subprocess.run(source['ssh']+['python3 -'], input=script, capture_output=True,
                               text=True, timeout=30)
            if r.returncode:
                status.append(dict(host=source['host'], transfer_error=r.stderr[-300:])); continue
            item = json.loads(r.stdout)
            expected = config.get('expected_pmm_model')
            rows.extend(row for row in item['results']
                        if expected is None or row.get('pmm_model') == expected)
            status.append(dict(host=source['host'], completed=item['completed'],
                               backend_failed=item['backend_failed']))
        ids = [row['id'] for row in rows]
        if len(set(ids)) != len(ids): raise ValueError('duplicate direct-control results')
        result = dict(status='COMPLETE' if len(rows) == 12 else 'PENDING',
                      controls=len(rows), hosts=status, results=sorted(rows, key=lambda x: x['id']))
        if any(s.get('backend_failed') for s in status): result['status'] = 'BACKEND_FAILED'
        if rows:
            for state in ['Lb', 'La']:
                errors = [row[f'{state}_error_ev'] for row in rows]
                result[f'{state}_MAE_ev'] = sum(abs(v) for v in errors)/len(errors)
                result[f'{state}_maximum_absolute_error_ev'] = max(map(abs, errors))
            with (root/'direct_controls.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(result['results'])
        temporary = root/'direct_controls.json.tmp'
        temporary.write_text(json.dumps(result, indent=2)+'\n'); temporary.replace(root/'direct_controls.json')
        print(json.dumps({k: v for k, v in result.items() if k != 'results'}), flush=True)
        if args.once or result['status'] != 'PENDING': return
        time.sleep(30)


if __name__ == '__main__': main()
