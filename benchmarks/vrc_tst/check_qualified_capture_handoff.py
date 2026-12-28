"""Match qualified saved capture counts to explicit archived inner exits.

No surface evaluation, interpolation between J sectors, or electronic job.
The inner channels remain an independently identified composite model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('request','internal','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--captures',type=Path,nargs='+',required=True)
    p.add_argument('--host',required=True)
    a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():
        raise ValueError('verified remote compute host required')
    from matrix_kinetics.master_equation.capture_matching import match_statistical_capture
    from matrix_kinetics.master_equation.molecular_inputs import ResolvedMicrocanonicalFlux,average_resolved_crp
    from matrix_kinetics.master_equation.states import StateMeasure,association_from_shared_crp
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    req=json.loads(a.request.read_text());w=req['wells'][0]
    energy=np.asarray(w['energy_cm']);width=np.asarray(w['width_cm']);j=np.asarray(w['J'])
    if not np.allclose(width,width[0]):raise ValueError('uniform archived grains required')
    de=float(width[0]);internal=np.load(a.internal)['counts'];ie=np.arange(len(internal))*de
    rows=[];identities=set()
    for folder in a.captures:
        result=json.loads((folder/'result.json').read_text());identities.add(result['potential_id'])
        packet=np.load(folder/'resolved.npz');ce=packet['energy_cm'];cj=packet['j'];raw=packet['crp']
        step=int(round(de/(ce[1]-ce[0])))
        if step<1 or not np.isclose(step*(ce[1]-ce[0]),de):raise ValueError('commensurate native energy grids required')
        ce=ce[::step];raw=raw[:,::step]
        active=energy+width/2<=ce[-1];ea=energy[active];ja=j[active];wa=width[active]
        values=np.zeros(len(ea))
        for label in np.unique(ja):
            src=np.flatnonzero(cj==label)
            if len(src)!=1:raise ValueError('missing angular sector')
            curve=convolve_discrete_measure(raw[src[0]],de,ie[internal>0],internal[internal>0],algorithm='positive_direct')
            mask=ja==label
            values[mask]=average_resolved_crp(np.arange(len(curve))*de,curve,ea[mask],wa[mask],closed_below_support=True)
        for cutoff in (6000.,9000.,11980.):
            keep=ea+wa/2<=cutoff
            states=StateMeasure(w['well'],ea[keep],wa[keep],np.asarray(w['log_counts'])[active][keep],req['energy_reference'],tuple(w['included_sectors']),ja[keep])
            def flux(v):return ResolvedMicrocanonicalFlux(states.energy_cm,states.j,v,states.reference,states.sectors,{})
            cap=flux(values[keep]);products={c['name']:flux(np.asarray(c['crp'])[active][keep])for c in req['product_channels']}
            effective,qa=match_statistical_capture(cap,products)
            rates={name:[association_from_shared_crp(states,f.crp,t,reactant_log_partition_per_cm3=q)[0]for t,q in zip(req['temperatures_K'],req['capture']['reactant_log_partition_per_cm3'])]for name,f in {'capture':cap,**effective}.items()}
            rows.append(dict(lower_radius_angstrom=min(result['candidate_distances_angstrom']),upper_energy_cm=cutoff,rates_cm3_molecule_s=rates,maximum_relative_flux_closure=qa['maximum_relative_flux_closure'],potential_id=result['potential_id'],capture_result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()))
    if len(identities)!=1:raise ValueError('boundary comparison requires one identical field')
    output=dict(temperatures_K=req['temperatures_K'],rows=rows,scope='collision-free statistical complex; qualified acquired capture field and archived composite inner channels',inner_fit_qualified=False,new_electronic_jobs=0,reference_request=str(a.request),request_sha256=hashlib.sha256(a.request.read_bytes()).hexdigest(),internal_sha256=hashlib.sha256(a.internal.read_bytes()).hexdigest())
    a.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
