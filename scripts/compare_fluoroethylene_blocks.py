"""Compare saved same-field low-band diagnostics without claiming convergence.

Changing candidates changes the importance-sampling distribution, even with
the same Sobol seed. Such comparisons do not isolate candidate truncation
from quadrature error. Harmonic-parent labels are guides for tracking only.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summaries',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();host=require_compute_host()
    targets=[np.eye(12,dtype=int)[i] for i in range(5)]+[2*np.eye(12,dtype=int)[0]]
    cases=[];source=None
    for path in a.summaries:
        data=json.loads(path.read_text());meta=data['provenance']
        if source is None:source=meta['field_sha256']
        if meta['field_sha256']!=source:raise ValueError('identical resident field/reference required')
        parents=np.array(data['dominant_normal_parents']);weights=np.array(data['dominant_weights'])
        bands=[]
        for target in targets:
            found=np.flatnonzero(np.all(parents==target,axis=1))
            if not len(found):
                bands.append(dict(parent=target.tolist(),status='parent not identified'));continue
            index=int(found[np.argmax(weights[found])])
            bands.append(dict(parent=target.tolist(),root=index,origin_cm=data['origins_cm'][index],
                parent_weight=float(weights[index]),status='tracked' if weights[index]>.5 else 'ambiguous mixing'))
        cases.append(dict(summary=str(path),chart=meta['chart'],products=meta['products'],
            grid=meta['grid'],width=meta['width'],power=meta['power'],seed=meta['seed'],
            bath_total=meta['bath_total'],balanced_correlation_degree=meta.get('balanced_correlation_degree',0),
            ground_energy_cm=data['ground_energy_cm'],bands=bands))
    report=dict(host=host,field_sha256=source,cases=cases,electronic_evaluations=0,
        scope=__doc__,physical_convergence_certified=False)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
