"""Separate resonance-window model sensitivity from PAS reduction error."""
import json,time
from itertools import combinations,product
import numpy as np
from qualify_pas_h2co import (
    ARCHIVE,
    OUTPUT,
    REPORT,
    canonical_sctst_flux,
    normal_form,
    pas_coverage_projection,
    serial,
    states,
)


def run():
    archive=dict(np.load(ARCHIVE));refs=dict(np.load(REPORT/'tiered_irc_fields.npz'))
    plans=json.loads((REPORT/'pas_irc_transverse_validation.json').read_text())
    json.loads(OUTPUT.read_text());out=dict(schema='matrix.pas_resonance_controls.v1',charts={},maximum_quanta=6,
        temperatures_K=[600.,800.,1000.],action_interval=[-8.,8.],classification_budget=.05)
    target=REPORT/'pas_resonance_controls.json'
    for kind in ['internal','cartesian']:
        H=archive[f'{kind}_H'];metric=tuple(archive[f'{kind}_metric_{key}'] for key in ['G','G1','G2','scalar'])
        C=refs[f'{kind}_0_reference_C'];Q=refs[f'{kind}_0_reference_Q']
        p=plans['charts'][kind]['primary_modes'];a=plans['charts'][kind]['auxiliary_modes']
        model=pas_coverage_projection(C,Q,reaction_mode=0,primary_modes=p,auxiliary_modes=a)
        rows=[];out['charts'][kind]=dict(cases=rows)
        for window in [1e-8,50.,100.,150.,200.]:
            pair={}
            for name,c,q in [('full',C,Q),('PAS',model['cubic'],model['quartic'])]:
                tic=time.perf_counter();nf=normal_form(H,c,q,metric,window=window)
                data=canonical_sctst_flux(nf,states(6),action_interval=(-8.,8.),temperatures_K=[600.,800.,1000.],spectral_backend='sparse_blocks')
                pair[name]=dict(log_flux=data['log_flux'],elapsed_s=time.perf_counter()-tic,
                    retained_bath_resonances=nf.diagnostics['retained_bath_resonances'],maximum_block=max(data['exact_spectral_block_sizes']))
            rows.append(dict(window_cm=window,models=pair,PAS_relative_error=np.expm1(pair['PAS']['log_flux']-pair['full']['log_flux'])))
            print(kind,'resonance',window,rows[-1]['PAS_relative_error'],flush=True);target.write_text(json.dumps(serial(out),indent=2)+'\n')
        nf=normal_form(H,C,Q,metric,window=100.)
        w=nf.field.signed_frequencies_cm
        # Four-distinct potential quartics containing r cannot commute with I.
        # At planar Cs, the sole out-of-plane mode occurs once in forbidden terms.
        allowed=[key for key in combinations(range(1,6),4) if 2 not in key]
        gaps=[min(abs(sum(sign*w[i] for sign,i in zip(signs,key))) for signs in product([-1,1],repeat=4)) for key in allowed]
        out['charts'][kind]['four_distinct_quartic_audit']=dict(Cs_allowed_stable_keys=allowed,
            minimum_harmonic_divisor_cm=min(gaps),largest_tested_window_cm=200.,
            no_retained_four_distinct_potential_quartics_at_tested_windows=min(gaps)>200.)
        target.write_text(json.dumps(serial(out),indent=2)+'\n')
    return out

if __name__=='__main__':run()
