"""Remote lightweight integration: warm windows keep target identity and X."""
import json
import numpy as np
from matrix_pdvci.algebraic import (coordinate_terms,algebraic_vp2td_reference,
    BosonPolynomial,GradedBosonOperator)
from complete_methanol_comparison import solve_coupled_targets


def test_guarded_window_resumes_target_without_resetting_history(tmp_path):
    w=(1000.,1100.,1800.);zero=BosonPolynomial.zero(3)
    first=coordinate_terms(3,[(4.,((0,'q'),(1,'q'))),(8.,((1,'q'),(2,'q')))])
    props={}
    for i in range(3):
        p=GradedBosonOperator(coordinate_terms(3,[(1.,((i,'q'),))]),zero,zero)
        props[f'mu{i}']=p;props[f'character{i}']=p
    ref=algebraic_vp2td_reference(w,first,zero,properties=props,resonance_window_cm=200.)
    model=tmp_path/'model';model.mkdir()
    (model/'model_identity.json').write_text(json.dumps({'mode_sha256':[]}))
    (tmp_path/'reference_identity.json').write_text(json.dumps({'local_bonds':[]}))
    (tmp_path/'full_gvpt2_reference.json').write_text(json.dumps({'rows':[{'fundamental_cm':x} for x in w]}))
    np.savez(tmp_path/'mixed_gf.npz',mapping=np.eye(3))
    for width in (400.,800.):
        solve_coupled_targets(tmp_path,model_directory='model',target_modes=(0,),
            window_cm=width,guarded=True,preloaded_reference=ref)
    root=model/'target_windows_Q3_reference_ground_membership0.1_targeted_guarded'
    a=json.loads((root/'W400/mode01/mixed_refinement.json').read_text())
    b=json.loads((root/'W800/mode01/mixed_refinement.json').read_text())
    assert b['history'][0]['continued_reference']
    assert b['history'][0]['origins_cm']==a['history'][-1]['origins_cm']
    assert b['provenance']['source_X_rebuilt'] is False
    assert b['provenance']['external_state_sums']==0
    assert abs(b['history'][-1]['origins_cm'][1]-a['history'][-1]['origins_cm'][1])<.2
