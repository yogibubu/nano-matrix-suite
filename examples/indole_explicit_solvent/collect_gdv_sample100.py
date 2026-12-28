#!/usr/bin/env python3
"""Collect scalar results; preserve stratum populations in the 100-frame mean."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time


def reduce_sample(plan, results):
    expected = {row['id']: row for row in plan['configurations']}
    ids = [row['id'] for row in results]
    if len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError('all unique predeclared configurations are required; do not reweight partial data')
    for row in results:
        if row['status'] != 'PASS' or row['input_sha256'] != expected[row['id']]['input_sha256']:
            raise ValueError('unqualified or mismatched native result')
    summary = {}
    for state in ['Lb', 'La']:
        mean = sum(expected[row['id']]['weight']*row['states'][state]['shift_ev'] for row in results)
        spread = math.sqrt(sum(expected[row['id']]['weight']*(row['states'][state]['shift_ev']-mean)**2 for row in results))
        variance = 0.
        for stratum in plan['strata']:
            values = [row['states'][state]['shift_ev'] for row in results
                      if expected[row['id']]['stratum'] == stratum['id']]
            n, population = len(values), stratum['population_frames']
            if n != stratum['sampled_frames']:
                raise ValueError('stratum size differs from the frozen design')
            if n < population:
                if n < 2:
                    raise ValueError('at least two observations needed for sampling uncertainty')
                local_mean = sum(values)/n
                sample_variance = sum((x-local_mean)**2 for x in values)/(n-1)
                variance += stratum['population_weight']**2*(1-n/population)*sample_variance/n
        summary[state] = dict(mean_shift_ev=mean, weighted_spread_ev=spread,
            finite_population_selection_SE_ev=math.sqrt(variance))
    return dict(status='COMPLETE', configurations=len(results), summary=summary,
        uncertainty_scope='random subsampling of the fixed 4000 frames; excludes MD trajectory uncertainty')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('configuration', type=Path)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.configuration.read_text())
    root = Path(config['output'])
    root.mkdir(exist_ok=True, parents=True)
    plan = json.loads(Path(config['plan']).read_text())
    while True:
        results, hosts = [], []
        for source in config['sources']:
            code = ('import json\nfrom pathlib import Path\n'
                    f'p=Path({source["directory"]!r})\n'
                    'print(json.dumps(dict(execution=json.loads((p/"execution.json").read_text()) if (p/"execution.json").exists() else {},'
                    'data=json.loads((p/"results.json").read_text()) if (p/"results.json").exists() else {})))\n')
            try:
                response = subprocess.run(source['ssh']+['python3 -'], input=code,
                    capture_output=True, text=True, timeout=30)
                if response.returncode:
                    raise RuntimeError(response.stderr[-300:])
                data = json.loads(response.stdout)
                results.extend(data['data'].get('results', []))
                hosts.append(dict(data['execution'], host=source['host']))
            except (subprocess.TimeoutExpired, RuntimeError) as exc:
                hosts.append(dict(host=source['host'], transfer_error=str(exc)))
        if len(results) > plan['sample_size']:
            raise ValueError('results exceed the authorized sample')
        report = dict(status='RUNNING', completed=len(results), planned=plan['sample_size'], hosts=hosts, results=results)
        if len(results) == plan['sample_size']:
            report.update(reduce_sample(plan, results))
        elif any(row.get('status') == 'STOPPED_FOR_QUALIFICATION' for row in hosts):
            report['status'] = 'STOPPED_FOR_QUALIFICATION'
        temporary = root/'sample_results.tmp'
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(root/'sample_results.json')
        print(json.dumps({key:value for key,value in report.items() if key != 'results'}), flush=True)
        if args.once or report['status'] != 'RUNNING':
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
