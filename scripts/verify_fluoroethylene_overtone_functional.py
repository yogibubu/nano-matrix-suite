"""Compare the frozen contrast with independent exact Gaussian moments."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_reference import write_frozen


def gaussian_moment(degree):
    return 0. if degree%2 else math.prod(range(1,degree,2))/2**(degree//2)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    source=root/'proposed_dipole_validation36.json';digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=(root/'proposed_dipole_validation36.sha256').read_text().strip():raise ValueError('proposal changed')
    plan=json.loads(source.read_text());q=np.array([point['q_curvilinear'] for point in plan['points']])
    weight=np.array([(-2 if point['target_level']=='zero' else 1)/36 for point in plan['points']])
    errors=[];aliases=[]
    for degree in range(6):
        for ids in itertools.combinations_with_replacement(range(12),degree):
            powers=np.bincount(ids,minlength=12)
            exact=(2*gaussian_moment(int(powers[0])+2)-gaussian_moment(int(powers[0])))/math.sqrt(2)
            exact*=math.prod(gaussian_moment(int(n)) for n in powers[1:])
            finite=float(weight@np.prod(q**powers,axis=1)/(2*math.sqrt(2)))
            if degree<=4:errors.append(abs(exact-finite))
            elif abs(exact-finite)>1e-10:aliases.append(dict(indices=list(ids),alias=finite-exact))
    maximum=max(errors)
    if maximum>1e-13 or not aliases:raise ValueError('claimed functional exactness/limitation failed')
    report=dict(host=host,plan_sha256=digest,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        maximum_degree_four_functional_error=maximum,degree_four_monomials=len(errors),
        degree_five_aliased_monomials=len(aliases),maximum_degree_five_alias=max(abs(v['alias']) for v in aliases),
        examples=aliases[:8],passed=True,
        scope='Independent Gaussian moment check; degree-four exactness and degree-five failure are both required. This is not an anharmonic intensity convergence certificate.')
    write_frozen(root/'overtone_functional_verification_v2.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
