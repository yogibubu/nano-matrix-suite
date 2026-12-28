#!/usr/bin/env python3
"""Promote six independently accepted, finite-domain ZAFF radial artifacts."""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT)]+[str(p) for p in (ROOT/'packages').glob('*/src')]
from tools.validation.run_zaff_lanthanide_qualification import verified_host,digest
from matrix_architect.lanthanide_qualification import qualify_lanthanide_radial_channel,model_fingerprint


def export(source, output):
    verified_host();library=json.loads(source.read_text())
    if set(library['cases'])!={'LaF3','LaCl3','GdF3','GdCl3','LuF3','LuCl3'}:raise ValueError('the fixed six-case qualification panel is required')
    for case,record in library['cases'].items():
        prior=record['model'];old=record['qualification'];reference=record['reference']
        if old.get('passed') is not True or not all(v is True for v in old['checks'].values()):raise ValueError('cannot promote failed qualification: '+case)
        if model_fingerprint(prior)!=old['model_sha256']:raise ValueError('stale fitted model: '+case)
        reference_sha=hashlib.sha256(json.dumps(reference,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if reference_sha!=old['reference_sha256']:raise ValueError('stale electronic reference: '+case)
        model=deepcopy(prior)
        for bond in model['bonds']:bond['uncertainty_class']='INDEPENDENTLY_QUALIFIED_FINITE_RADIAL_CHANNEL'
        model['qualified_lanthanide_radial_domain']={'schema':'matrix.zaff.qualified_radial_domain.v1',
            'case':case,'radius_interval_angstrom':old['qualified_radius_interval_angstrom'],
            'reference_sha256':old['reference_sha256'],'global_elemental_or_angular_qualification':False}
        # Rebind the promoted metadata to the same untouched electronic
        # controls. No parameter fitting or source calculation occurs here.
        new=qualify_lanthanide_radial_channel(model,reference,validation_indices=old['validation_indices'])
        if not new['passed']:raise ValueError('promoted artifact failed requalification: '+case)
        certificate=deepcopy(old);certificate.update(new)
        certificate['checks']={**old['checks'],**new['checks']}
        certificate['passed']=all(certificate['checks'].values())
        certificate['prepromotion_model_sha256']=old['model_sha256']
        record['model']=model;record['qualification']=certificate
    library['qualified_count']=6
    library['promotion_input_sha256']=digest(source)
    import matrix_architect.lanthanide_qualification as owner
    library['qualification_owner_sha256']=digest(owner.__file__)
    library['curvature_reference_estimator']='THREE_NODE_E_G_QUINTIC_HERMITE_SINGLE_STEP'
    library['electronic_calculations_during_promotion']=0
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(library,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('PROMOTED',len(library['cases']),'qualified radial artifacts',digest(output),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();export(args.source.resolve(),args.output.resolve())
if __name__=='__main__':main()
