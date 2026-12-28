"""Sparse energy/gradient acquisition preserves already available derivatives."""
import numpy as np
from itertools import product
from matrix_zaff.incremental import InternalCoordinate,IncrementalPotential,IncrementalTerm
from matrix_zaff.reduced_internal import ReducedInternalCatalog,plan_reduced_acquisition,fit_reduced_internal


def problem():
 axes=tuple(InternalCoordinate(str(i),'local_polynomial',0.,(-1.,1.),4)for i in range(3))
 fixed={((i,1),):1.+i for i in range(3)}
 unknown={((0,1),(1,0)):.4,((0,2),(1,0)):.3,((0,1),(1,1)):.2,
          ((0,0),(1,0),(2,0)):.1}
 words=tuple(sorted(set(fixed)|set(unknown)))
 c=ReducedInternalCatalog(axes,words,((0,1,2),),words,((0,1),(0,2),(1,2)),((0,1,2),))
 old=[]
 for i in range(3):
  for d in (-.2,-.1,.1,.2):
   q=np.zeros(3);q[i]=d;old.append(q)
 mandatory=[(a,b,0.)for a,b in product((-.1,.1),repeat=2)]
 dense=list(product((-.1,.1),repeat=3))
 plan=plan_reduced_acquisition(c,[.1]*3,maximum_points=20,frozen_terms=fixed,
  existing_points=old,mandatory_points=mandatory,candidate_points=dense,inversion_pairs=True)
 truth=IncrementalPotential(axes,0.,tuple(IncrementalTerm(w,v)for w,v in (fixed|unknown).items()))
 return c,fixed,unknown,plan,truth,old


def test_rank_plan_uses_available_rows_and_pairs_new_points_before_acquisition():
 c,fixed,unknown,plan,truth,old=problem()
 assert plan['parameters']==len(unknown)
 assert plan['reused_points']==len(old)
 assert plan['new_points']<=6
 for q in plan['points']:assert any(np.max(abs(p+q))<1e-12 for p in plan['points'])
 design=c.design(plan['points'],plan['steps'])
 free=[i for i,w in enumerate(c.equivalence_keys)if w not in fixed]
 assert np.linalg.matrix_rank(design[:,:,free].reshape(-1,len(free)))==len(free)


def test_anchored_gradient_fit_preserves_fixed_field_without_hessians():
 c,fixed,unknown,plan,truth,_=problem()
 model,audit=fit_reduced_internal(c,plan,[truth.energy(q)for q in plan['points']],
  [truth.gradient(q)for q in plan['points']],energy_reference=0.,source_sha256='a'*64,
  fixed_coefficients=fixed,incremental_mixed=True)
 got={t.factors:t.coefficient for t in model.terms}
 for w,v in (fixed|unknown).items():np.testing.assert_allclose(got[w],v,atol=1e-12)
 assert audit['frozen_parameters']==len(fixed)
 assert audit['rank']==len(unknown)


def test_omitted_three_index_quartic_cannot_change_axial_or_geminal_anchors():
 c,fixed,unknown,plan,truth,_=problem()
 contaminated=IncrementalPotential(c.coordinates,0.,tuple(truth.terms)+(IncrementalTerm(((0,1),(1,0),(2,0)),5.),))
 model,audit=fit_reduced_internal(c,plan,[contaminated.energy(q)for q in plan['points']],
  [contaminated.gradient(q)for q in plan['points']],energy_reference=0.,source_sha256='b'*64,
  fixed_coefficients=fixed,incremental_mixed=True)
 got={t.factors:t.coefficient for t in model.terms}
 for w,v in (fixed|unknown).items():
  if w!=((0,1),(1,1)):np.testing.assert_allclose(got[w],v,atol=1e-12)


def test_production_keymaker_protocol_plans_and_fits_the_same_increment():
 from dataclasses import asdict
 from matrix_architect.reduced_internal_protocol import run_essential_gradient_protocol
 from matrix_core.protocol_library import load_keymaker_protocol_library
 c,fixed,unknown,plan,truth,old=problem()
 route=load_keymaker_protocol_library().resolve_action('prediction_assignment','architect.essential_gradient_zaff')
 assert route.protocol_id=='zaff-essential-eg-pdvci.v1'
 payload=dict(schema='matrix.architect.essential_gradient_request.v1',coordinate_frame='curvilinear',
  coordinates=[asdict(x)for x in c.coordinates],coefficient_words=c.terms,
  fixed_coefficients=[dict(word=w,coefficient=v)for w,v in fixed.items()],steps=[.1]*3,
  near_pairs=c.near_pairs,geminal_triples=c.geminal_triples,existing_points=np.asarray(old),
  mandatory_points=[(a,b,0.)for a,b in product((-.1,.1),repeat=2)],candidate_points=list(product((-.1,.1),repeat=3)),
  inversion_pairs=True,maximum_new_logical_points=20,maximum_selected_products=128,
  source_X_sha256='a'*64,harmonic_reference_sha256='b'*64)
 result=run_essential_gradient_protocol(payload)
 q=result['plan']['points']
 payload.update(observations=dict(plan_sha256=result['plan_sha256'],energies=[truth.energy(x)for x in q],
  gradients=[truth.gradient(x)for x in q]),energy_reference=0.,source_sha256='c'*64,
  independent_controls=[dict(point=[.04,-.07,.05],energy=truth.energy([.04,-.07,.05]),gradient=truth.gradient([.04,-.07,.05]))],
  validation_tolerances=dict(energy=1e-10,scaled_gradient=1e-10))
 fitted=run_essential_gradient_protocol(payload)
 assert fitted['status']=='field-qualified'
 assert fitted['source_X_sha256']==payload['source_X_sha256']
 assert not fitted['source_X_rebuilt']and not fitted['full_force_field_constructed']
 import pytest
 extended=run_essential_gradient_protocol(dict(payload,maximum_selected_products=129))
 assert not extended['resource_budget_is_convergence_criterion']
 with pytest.raises(ValueError,match='resource budget'):
  run_essential_gradient_protocol(dict(payload,maximum_selected_products=0))
 with pytest.raises(ValueError,match='energies/gradients'):
  run_essential_gradient_protocol(dict(payload,displaced_hessians=1))


def test_oracle_formamide_fixture_replays_through_registered_owner():
 import json
 from pathlib import Path
 from matrix_architect.reduced_internal_protocol import run_essential_gradient_protocol
 base=Path(__file__).resolve().parents[1]/'docs/science/formamide_reduced_20261122/essential_eg'
 request=json.loads((base/'keymaker_request.json').read_text())
 expected=json.loads((base/'selected_couplings.json').read_text())
 result=run_essential_gradient_protocol(request)
 assert result['status']=='field-qualified'
 assert result['fit']['rank']==247 and result['fit']['frozen_parameters']==72
 coefficients={tuple(tuple(x)for x in r['factors']):r['coefficient']for r in result['potential']['terms']}
 for row in expected['coefficients']:
  np.testing.assert_allclose(coefficients[tuple(tuple(x)for x in row['word'])],row['coefficient_hartree'],atol=1e-12,rtol=0)
 assert result['validation']['maximum_energy_error']*219474.6313705<.03
 assert result['validation']['maximum_scaled_gradient_error']*219474.6313705<.0032
