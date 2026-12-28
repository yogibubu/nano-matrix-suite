"""Certify the zero-emission lower boundary within the conditional CH model."""
from pathlib import Path
import argparse, hashlib, json, platform
import numpy as np
from threadpoolctl import threadpool_limits
from continued_operators import energies, read_continuation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','diagonal','continuation','profiles','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--boundary-cm',type=float,default=2500.)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    request=json.loads((a.profiles/'request.json').read_text())
    expected={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        (a.inputs/'field.npz',a.inputs/'dipole.npz',a.inputs/'reference.npz',a.diagonal)}
    continuation_hash=hashlib.sha256(a.continuation.read_bytes()).hexdigest()
    if request['input_sha256']!=expected or request['continuation_sha256']!=continuation_hash:
        raise ValueError('support certificate and profiles differ in molecular identity')
    with np.load(a.inputs/'field.npz') as z:w=z['frequencies_cm']
    with np.load(a.diagonal) as z:linear=z['linear_cm'];X=z['quadratic_cm']
    continuation=read_continuation(a.continuation,linear,X)
    records=json.loads((a.profiles/'report.json').read_text())['records']
    with np.load(a.profiles/f'E{a.boundary_cm:g}/profiles.npz') as z:
        grid=z['grid_cm'];boundary_profile=z['profiles_relative']
    if np.any(boundary_profile):raise ValueError('lower boundary is not a zero-emission anchor')
    halfwidth=200.;photon_min=float(grid[0]-(grid[1]-grid[0])/2)
    required_lower_max=a.boundary_cm+halfwidth-photon_min
    exact=next(r for r in records if r['sampling'].get('exact_enumeration') and
        r['sampling']['lower_energy_window_cm'][0]<0 and r['sampling']['lower_energy_window_cm'][1]>required_lower_max)
    folder=a.profiles/f"E{exact['energy_cm']:g}"
    with np.load(folder/'profiles.npz') as z:states=z['backgrounds']
    state_set=set(map(tuple,states));ceiling=exact['sampling']['lower_energy_window_cm'][1]
    eye=np.eye(len(w),dtype=int);missing=0;minimum_upper=np.inf;checked=0
    if tuple(np.zeros(len(w),dtype=int)) not in state_set:raise ValueError('ground product absent')
    for i,state in enumerate(states):
        value=float(energies(state,linear,X,continuation))
        children=state+eye;values=energies(children,linear,X,continuation)
        if np.any(values<=value):raise ValueError('nonmonotone lower energy')
        missing+=sum(tuple(child) not in state_set for child in children[values<ceiling])
        if value>required_lower_max:continue
        with np.load(folder/f'packet_{i:04d}.npz') as z:
            if not np.array_equal(z['background'],state):raise ValueError('wrong packet background')
            gaps=z['gaps_cm'];lower=float(z['lower_cm'])
        keep=(gaps>=photon_min)&(gaps<grid[-1]+(grid[1]-grid[0])/2)
        if np.any(keep):minimum_upper=min(minimum_upper,float(np.min(lower+gaps[keep])))
        checked+=1
    qualified=missing==0 and np.isfinite(minimum_upper) and minimum_upper>a.boundary_cm+halfwidth
    if not qualified:raise AssertionError('zero-emission boundary not established')
    report=dict(qualified=True,host=platform.node(),input_sha256=expected,continuation_sha256=continuation_hash,
        profile_boundary_cm=a.boundary_cm,upper_shell_halfwidth_cm=halfwidth,photon_min_cm=photon_min,
        required_lower_maximum_cm=required_lower_max,exact_lower_states=len(states),missing_increment_children=missing,
        relevant_backgrounds_checked=checked,minimum_relevant_upper_energy_cm=minimum_upper,
        scope='Within the retained translated CH packets and photon window. Complete lower-product enumeration follows from ground inclusion, monotonicity and increment closure. No CH emission is assigned below this boundary; this is not a certificate for transitions outside the conditional packet model.')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
