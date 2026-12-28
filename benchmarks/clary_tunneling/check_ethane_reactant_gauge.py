"""Validate reuse of the archived minimum cubic in its recovered mode gauge.

Diagnostic evaluation of the original analytical PES; no data enter the fit.
"""
import json,socket
import numpy as np
import prepare_ethane_native_transfer as p
from qualify_pas_hch4 import Provider
from extend_polyatomic_campaign import load_ethane_surface
from matrix_smith import read_gic_definition_from_xyzin


def run(ts_only=False):
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    pes=load_ethane_surface();prep=json.loads((p.DATA/'reference_preparation.json').read_text())
    xyz=np.array(prep['reactant_embedded_xyz_A']);m=dict(np.load(p.FOLDER/'stationary_modes.npz'))
    def fragment(q):
        x=xyz.copy();x[:8]=q;return pes(x)
    if ts_only:
        xyz=np.array(prep['TS_xyz_A'])
        from extend_polyatomic_campaign import chemical_chart
        provider=Provider(pes,xyz,m['tf'],m['tv'],'internal',chemical_chart(),masses=p.MASS)
        d=dict(np.load(p.DATA/'TS_SAM_reference.npz'));nfull=len(m['tf'])
    else:
        provider=Provider(fragment,xyz[:8],m['rf'],m['rv'],'internal',
            read_gic_definition_from_xyzin(p.DATA/'reactant.xyzin'),masses=p.MASS[:8])
        archive=p.FOLDER/'reactant_gauge_bound_quartic.npz'
        d=dict(np.load(archive if archive.exists() else p.DATA/'reactant_SAM_field.npz'));nfull=len(m['rf'])
    active=d['active_modes'];c=d['cubic']
    diagonal=np.array([abs(c[i,i,i]) for i in range(len(active))]);chosen=np.argsort(diagonal)[-2:]
    directions=[np.eye(len(active))[i] for i in chosen]
    u=np.random.default_rng(827).normal(size=len(active));directions.append(u/np.linalg.norm(u))
    rows=[]
    for u in directions:
        derivatives=[]
        for step in (.04,.06):
            q=np.zeros(nfull);q[active]=step*u
            derivatives.append((provider.hessian(q)-provider.hessian(-q))[np.ix_(active,active)]/(2*step))
        actual=(.06**2*derivatives[0]-.04**2*derivatives[1])/(.06**2-.04**2)
        expected=np.einsum('ijk,k->ij',c,u)
        rows.append(dict(maximum_cubic_difference_cm=float(np.max(abs(actual-expected)))))
    report=dict(source='TS' if ts_only else 'gauge-bound reactant cubic, same analytical PES and SMITH chart',
        diagnostic_only=True,source_points_used_by_fit=0,checks=rows,
        qualified=all(r['maximum_cubic_difference_cm']<10 for r in rows))
    out=p.ROOT/'docs/reports/native_positive_transverse_response_20261026/H_C2H6'/('TS_gauge_check.json' if ts_only else 'reactant_gauge_check.json')
    out.write_text(json.dumps(report,indent=2)+'\n');print('ETHANE_REACTANT_GAUGE',report,flush=True)
    if not report['qualified']:raise ValueError('archived minimum cubic gauge was not recovered')


if __name__=='__main__':
    import sys
    run(ts_only='--TS-only' in sys.argv)
