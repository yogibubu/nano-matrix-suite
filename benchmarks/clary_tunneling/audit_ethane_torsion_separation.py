"""Geometry-only audit of torsion left in the archived SAM subspace.

No source observations, DVR nodes or kinetic parameters are acquired/changed.
"""
import json,socket
import numpy as np
from extend_polyatomic_campaign import ETHANE,ROOT,MASSES,torsion_velocity


def run():
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    folder=ROOT/'docs/reports/native_positive_transverse_response_20261026/H_C2H6'
    manifest=json.loads((folder/'source_adapter/H_C2H6/owner_aligned_fields/fields.json').read_text())
    raw=json.loads((ETHANE/'path_chemical.json').read_text());points={float(r['arc_A_sqrt_amu']):r for r in raw['points']}
    records=json.loads((ETHANE/'SAM_path_fields.json').read_text())['records']
    packets={float(np.load(ETHANE/'SAM_path_fields'/r['archive'])['arc']):dict(np.load(ETHANE/'SAM_path_fields'/r['archive'])) for r in records}
    rows=[]
    for item in manifest['nodes']:
        arc=float(item['arc_A_sqrt_amu']);r=points[arc];d=packets[arc]
        bath=np.array(r['vectors']);tangent=np.array(r['tangent']);tangent/=np.linalg.norm(tangent)
        torsion=torsion_velocity(np.array(r['xyz_A']),MASSES);torsion/=np.linalg.norm(torsion)
        irc=float(tangent@torsion);transverse=torsion-irc*tangent;norm=np.linalg.norm(transverse)
        if norm<1e-12:raise ValueError('torsion indistinguishable from reaction tangent')
        transverse/=norm;active=d['active_modes']-1;lam=int(d['excluded_LAM_transverse_index'])
        q=np.linalg.qr(bath[:,active])[0]
        retained=float(np.linalg.norm(q.T@transverse)**2)
        removed=float((bath[:,lam]@transverse)**2)
        overlaps=abs(bath[:,active].T@transverse)**2;order=np.argsort(overlaps)[::-1][:3]
        rows.append(dict(arc=arc,excluded_mode=lam,removed_torsion_fraction=removed,
            torsion_remaining_in_SAM_fraction=retained,IRC_torsion_overlap_squared=irc*irc,
            leading_retained_modes=[dict(raw_transverse_mode=int(active[i]),frequency_cm=float(r['frequencies_cm'][active[i]]),torsion_overlap_squared=float(overlaps[i])) for i in order]))
    report=dict(schema='matrix.ethane.torsion_separation_audit.v1',new_source_observations=0,
        frozen_TS_DVR_in_both_rates=True,rows=rows,maximum_retained_torsion_fraction=max(r['torsion_remaining_in_SAM_fraction'] for r in rows),
        conclusion='removing the single most torsional normal mode is not exact geometric SAM/LAM separation')
    (folder/'torsion_separation_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in rows:print('ETHANE_TORSION',r['arc'],'excluded',r['excluded_mode'],'SAM fraction',r['torsion_remaining_in_SAM_fraction'],'IRC',r['IRC_torsion_overlap_squared'],flush=True)


if __name__=='__main__':run()
