"""Apply fixed observable gates to completed, frozen-data emission profiles."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from scipy.integrate import trapezoid


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('criteria',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    base=a.root/'torsion-path-emission-44';criteria=json.loads(a.criteria.read_text());reference=np.loadtxt(base/'emission-basis71.tsv');x=reference[:,0];y=reference[:,1];y=y/trapezoid(y,x);centroid=trapezoid(x*y,x)
    cases=[('basis61',base/'emission-basis61.tsv'),('tail_minus',a.root/'torsion-tail-minus-emission-44/emission-basis71.tsv'),('tail_plus',a.root/'torsion-tail-plus-emission-44/emission-basis71.tsv'),('wall85_basis81',a.root/'torsion-wall-emission-44/emission-basis81.tsv'),('bin_half',a.root/'torsion-binhalf-emission-44/emission-basis71.tsv')];report=dict(host=socket.getfqdn(),criteria=criteria,reference='basis71, wall75, one-cm bins',global_potential_qualification='failed and retained',new_electronic_jobs=0,cases={})
    for name,path in cases:
        d=np.loadtxt(path)
        if not np.allclose(d[:,0],x,atol=1e-8,rtol=0):raise ValueError('Identical photon axes required')
        v=d[:,1]/trapezoid(d[:,1],x);row=dict(profile_L1=float(trapezoid(abs(v-y),x)),peak_normalized_profile_difference=float(abs(v-y).max()/y.max()),centroid_change_cm=float(trapezoid(x*v,x)-centroid));row['passed']=row['profile_L1']<=criteria['maximum_profile_L1'] and row['peak_normalized_profile_difference']<=criteria['maximum_peak_normalized_profile_difference'] and abs(row['centroid_change_cm'])<=criteria['maximum_centroid_difference_cm'];report['cases'][name]=row
    traces=[]
    for folder in ('torsion-path-emission-44','torsion-tail-minus-emission-44','torsion-tail-plus-emission-44','torsion-wall-emission-44','torsion-binhalf-emission-44'):
        q=json.loads((a.root/folder/'qualification.json').read_text())
        for row in q['cases']:traces.append(row['discarded_population']<=criteria['maximum_discarded_initial_population'] and abs(row['torsional_FC_sum']-1)<=criteria['maximum_torsional_sum_rule_error'])
    report['thermal_and_FC_trace_passed']=all(traces);report['emission_domain_qualified']=all(row['passed'] for row in report['cases'].values()) and all(traces);(base/'observable-qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
