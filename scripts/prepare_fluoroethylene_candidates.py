"""Enlarge a saved molecular candidate space without sampling or QM jobs."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from balanced_rovib_candidates import translated_correlation_space


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bath',type=int,default=6);p.add_argument('--balanced',type=int,default=5)
    p.add_argument('--new-energy-cap',type=float,default=14000);p.add_argument('--maximum-states',type=int,default=40000)
    a=p.parse_args();host=require_compute_host();meta=json.loads(a.source.with_suffix('.json').read_text());saved=np.load(a.source)
    groups=tuple(map(tuple,meta['groups']));parents=tuple(np.array(p) for p in meta['block_harmonic_parents'])
    energies=[np.array(b['energies_cm']) for b in meta['block_details']]
    weights=[p.sum(axis=1) for p in parents];new=set()
    def energy(row):return sum(e[level]-e[0] for e,level in zip(energies,row))
    def visit(prefix,remaining):
        b=len(prefix)
        if b==len(groups):
            if energy(prefix)<=a.new_energy_cap:new.add(tuple(prefix))
            return
        for level,weight in enumerate(weights[b]):
            if weight<=remaining:visit(prefix+[level],remaining-int(weight))
    visit([],a.bath)
    targets=[np.zeros(12,int)]+[np.eye(12,dtype=int)[i] for i in range(5)]+[2*np.eye(12,dtype=int)[0]]
    translated=translated_correlation_space(parents,groups,targets,a.balanced,maximum_states=a.maximum_states)
    new|={row for row in translated if energy(row)<=a.new_energy_cap}
    # Retain ALL old configurations, including any above the new-point cap:
    # enlargement must not silently remove part of the validated old space.
    old=set(map(tuple,saved['configurations']));new|=old
    if len(new)>a.maximum_states:raise MemoryError('explicit candidate budget exceeded')
    rows=np.array(sorted(new,key=lambda row:(energy(row),row)),int);normal=np.zeros((len(rows),12),int)
    for b,group in enumerate(groups):normal[:,group]=parents[b][rows[:,b]]
    if a.output.exists() or a.output.with_suffix('.json').exists():raise ValueError('candidate checkpoint exists; preserve it')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,configurations=rows,normal_parents=normal,field_sha256=saved['field_sha256'])
    for key in ('symmetry_projection_removed','seconds','samples','power','seed'):meta.pop(key,None)
    meta.update(host=host,products=len(rows),bath_total=a.bath,balanced_correlation_degree=a.balanced,
        balanced_targets=[target.tolist() for target in targets],
        new_configuration_energy_cap_cm=a.new_energy_cap,old_configurations_preserved=len(old),candidate_only=True,
        candidate_generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_candidate_path=str(a.source),
        scope=__doc__,electronic_evaluations=0)
    a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('CANDIDATES',len(rows),'old',len(old),'new',len(rows)-len(old),'host',host,flush=True)


if __name__=='__main__':main()
