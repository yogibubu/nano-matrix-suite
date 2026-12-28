"""Assemble native SE observations from independently calculated isotope DVRs.

Preserves experimental constants, errors and substitutions. Provisional DVRs
require an explicit diagnostic flag and cannot silently become adopted data.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-request',type=Path,required=True)
    parser.add_argument('--observations',type=Path,required=True)
    parser.add_argument('--case',action='append',required=True,help='isotope_label=case_directory')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-provisional',action='store_true')
    args=parser.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    cases={}
    for value in args.case:
        label,path=value.split('=',1)
        if label in cases:raise ValueError('Duplicate isotope case')
        cases[label]=Path(path).resolve()
    with args.observations.open(newline='') as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;rows=list(reader)
    if set(cases)!={r['label'] for r in rows}:raise ValueError('Exactly one DVR per observed isotope required')
    metadata={};profiles=[]
    for row in rows:
        path=cases[row['label']];result=json.loads((path/'result.json').read_text())
        request=json.loads((path/'request.json').read_text());basis=json.loads((path/'basis.json').read_text())
        if not result['final_DeltaVib_ready'] and not args.allow_provisional:
            raise ValueError('Unqualified DVR requires --allow-provisional for a diagnostic fit')
        if len(result['DeltaVib_MHz'])!=3 or not all(map(math.isfinite,result['DeltaVib_MHz'])):
            raise ValueError('Three finite signed DeltaVib components required')
        profiles.append((result['active_states'],result['bath_states'],
                         request.get('occupation_budget',request.get('budget')),
                         tuple(sorted(basis['weights']))))
        metadata[row['label']]=dict(result_sha256=sha(path/'result.json'),request_sha256=sha(path/'request.json'),
            basis_sha256=sha(path/'basis.json'),path=str(path),final_DeltaVib_ready=result['final_DeltaVib_ready'])
        for axis,value in zip('ABC',result['DeltaVib_MHz']):row[f'delta_{axis}_MHz']=value
        row['correction_convention']='subtract'
        row['correction_source']=('Full isotope VPT2 retained tensor minus matched explicit-model counterterm '
            'plus isotope-specific full coupled 21-coordinate rotational response; '
            +('PROVISIONAL DIAGNOSTIC' if args.allow_provisional else 'qualified numerical result'))
    if len(set(profiles))!=1:raise ValueError('Isotope numerical profiles differ')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=dict(observations_sha256=sha(args.observations),fit_request_sha256=sha(args.fit_request),
        driver_sha256=sha(__file__),cases=metadata,numerical_profile=profiles[0],
        diagnostic_only=args.allow_provisional,new_QM=0)
    manifest_path=out/'assembly_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=json.loads(json.dumps(manifest)):
        raise ValueError('SE assembly checkpoint provenance changed')
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    csv_path=out/'observations_corrected.csv'
    with csv_path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    config=json.loads(args.fit_request.read_text());config['observations']=str(csv_path)
    config['inclusion_modes']=[False]
    config['diagnostic_only']=args.allow_provisional
    config['correction_assembly_manifest']=str(manifest_path)
    (out/'request.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__=='__main__':main()
