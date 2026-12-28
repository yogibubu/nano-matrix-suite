"""Read-only pivot/radial coverage and coordinate-conditioning audit."""
import argparse,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def audit(source,jobs_file,output):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pes import PairDistanceChart,FragmentBodyChart,RigidPoseChart
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    construction=json.loads((source/'construction.json').read_text())
    binding=json.loads((source/'demonstrated_scan_complete/molecular_bindings.json').read_text())
    curves=json.loads((source/'demonstrated_scan_complete/request.json').read_text())['training_lines']
    jobs={j['id']:j for j in json.loads(jobs_file.read_text())['jobs']}
    contacts={int(c['facet_index']):c for c in construction['attachment_records']}
    groups=tuple(tuple(a-1 for a in g) for g in construction['fragment_atoms'])
    train=np.setdiff1d(np.arange(len(data['xyz'])),data['held']);frame=tuple(binding['frame_atoms'])
    coverage=[]
    for line in curves:
        if np.intersect1d(line,data['held']).size:raise ValueError('excluded point entered radial coverage')
        ids=data['ids'][line].tolist();owners={int(jobs[i]['contact_owner']) for i in ids}
        if len(owners)!=1:raise ValueError('radial path spans inconsistent contact owners')
        owner=owners.pop();contact=contacts[owner]
        endpoints=contact['endpoints']
        if any(e['kind']!='ATOM' for e in endpoints):raise ValueError('this molecular audit requires declared atomic attachment endpoints')
        a,b=(int(e['identifier'])-1 for e in endpoints)
        x=data['xyz'][line];distance=np.linalg.norm(x[:,b]-x[:,a],axis=1)
        coverage.append(dict(contact_id=contact['contact_id'],owner=owner,pivot_atoms_zero_based=[a,b],
            source_ids=ids,pivot_pair_distances_angstrom=distance.tolist(),
            radial_node_count=len(line),reference_coordinate=construction['radial_reference_atoms_zero_based'],
            reference_and_pivot_coordinates_coincide=tuple(sorted((a,b)))==tuple(sorted(construction['radial_reference_atoms_zero_based']))))
    if {r['owner'] for r in coverage}!=set(contacts):raise ValueError('some declared attachment pair has no complete radial path')
    charts=dict(pair_distances=PairDistanceChart(tuple((b,a) for b in groups[1] for a in groups[0])),
        body=FragmentBodyChart(groups,frame),pose=RigidPoseChart(frame,groups[1]))
    conditioning={}
    for name,chart in charts.items():
        q,j=chart.jets(data['xyz'][train]);dq=np.einsum('nka,nap->nkp',data['frames'][train],j)
        singular=np.linalg.svd(dq,compute_uv=False);ratios=singular[:,0]/singular[:,-1]
        conditioning[name]=dict(feature_dimension=q.shape[1],condition_quantiles_50_90_100=np.quantile(ratios,[.5,.9,1.]).tolist(),
            minimum_smallest_singular_value=float(singular[:,-1].min()))
    record=dict(schema='matrix.capture.radial-data-audit.v1',host=host,
        observations_sha256=sha256_file(datafile),request_sha256=sha256_file(jobs_file),
        radial_paths=coverage,training_coordinate_conditioning=conditioning,
        training_count=len(train),control_ids=data['ids'][data['held']].tolist(),
        excluded_targets_used=False,new_qm_points=0,fit_procedure_changed=False,
        interpretation='coordinate conditioning is a diagnostic, not proof of the cause or solution of fitting errors')
    atomic_json_write(output,record,allow_nan=False)
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','jobs','output'):p.add_argument(n,type=Path)
    a=p.parse_args();audit(a.source,a.jobs,a.output)
