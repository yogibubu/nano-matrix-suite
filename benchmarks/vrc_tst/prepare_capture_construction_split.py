"""Version the user's denser construction design using geometry-only medoids."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def prepare(source, selected, target):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    oldheld=data['held'];ids=data['ids'];x=data['xyz']
    if len(x)!=424 or len(oldheld)!=32:raise ValueError('the fixed original molecular design is required')
    field=PairResidualInteraction.from_dict(json.loads(selected.read_text()))
    groups=field.chart.fragment_atoms;na,nb=map(len,groups)
    chart=PairDistanceChart(tuple((a,b) for a in groups[0] for b in groups[1]))
    q=chart.features(x)
    permutations=[]
    for p in field.residual.symmetry_permutations:
        pa=np.array(p[1:1+na])-1;pb=np.array(p[1+na:1+na+nb])-1-na
        permutations.append(tuple(int(a*nb+b) for a in pa for b in pb))
    strata={}
    for i in oldheld:strata.setdefault(str(ids[i]).rsplit('_',1)[0],[]).append(int(i))
    choices={};scores={};records=[]
    for key,members in sorted(strata.items()):
        members=sorted(members,key=lambda i:str(ids[i]));a=q[members]
        distance=np.full((len(a),len(a)),np.inf)
        for p in permutations:
            distance=np.minimum(distance,np.sqrt(np.mean((a[:,None]-a[:,p][None])**2,axis=2)))
        cost=distance.sum(1);scores[key]={i:float(v) for i,v in zip(members,cost)}
        choices[key]=min(members,key=lambda i:(scores[key][i],str(ids[i])))
        records.append(dict(stratum=key,candidates=[dict(id=str(ids[i]),index=i,geometric_medoid_score=scores[key][i]) for i in members]))
    allowners=set(map(int,data['owners'][oldheld]))
    while missing:=allowners-set(int(data['owners'][i]) for i in choices.values()):
        replacements=[]
        for key,members in strata.items():
            for i in members:
                if int(data['owners'][i]) not in missing:continue
                trial=dict(choices);trial[key]=i
                if len({int(data['owners'][j]) for j in trial.values()})<=len(allowners)-len(missing):continue
                replacements.append((scores[key][i]-scores[key][choices[key]],str(ids[i]),key,i))
        if not replacements:raise ValueError('one control per stratum cannot preserve contact ownership coverage')
        _,_,key,i=min(replacements);choices[key]=i
    held=np.array(sorted(choices.values()),int);promoted=np.setdiff1d(oldheld,held)
    if len(held)!=len(strata) or not len(promoted):raise ValueError('invalid construction/control split')
    target.mkdir(parents=True,exist_ok=True);(target/'fit_root_followed').mkdir(exist_ok=True)
    for name in ('construction.json','complex.xyzin','demonstrated_scan_complete','electronic','root_followed'):
        link=target/name
        if not link.exists():link.symlink_to(source/name)
        if link.resolve()!=(source/name).resolve():raise ValueError('original molecular binding changed')
    packet={key:data[key] for key in data.files};packet['held']=held
    manifest=dict(host=host,authorization='User requested more points for construction and fewer posterior controls',
        original_observations_sha256=sha256_file(datafile),training_count=len(x)-len(held),control_count=len(held),
        selection='one geometric medoid per original design stratum; RMS nuclear pair-distance metric; preserve contact-owner coverage; IDs break ties',
        control_indices=held.tolist(),control_ids=ids[held].tolist(),
        promoted_to_training_ids=ids[promoted].tolist(),geometric_strata=records,
        owners_preserved=sorted(allowners),energy_or_gradient_used_for_role_selection=False,new_qm_points=0,
        controls_are_previously_inspected=True,new_blind_test=False)
    manifest_path=target/'construction_split.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise ValueError('declared role version changed')
    atomic_json_write(manifest_path,manifest,allow_nan=False)
    newfile=target/'fit_root_followed/endpoints.npz'
    if not newfile.exists():np.savez_compressed(newfile,**packet)
    with np.load(newfile) as check:
        if any(not np.array_equal(check[k],packet[k]) for k in packet):raise ValueError('new dataset differs beyond the declared role change')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('geometric_strata','control_ids','promoted_to_training_ids')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','selected','target'):p.add_argument(name,type=Path)
    a=p.parse_args();prepare(*(getattr(a,n).resolve() for n in ('source','selected','target')))
