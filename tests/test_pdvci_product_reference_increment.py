"""Acquired mixed interactions update saved X without old contractions."""
import numpy as np
from matrix_pdvci import harmonic_mode
from matrix_pdvci.product_algebraic import (product_reference_with_accurate_modes,
    product_coordinate_terms,update_product_reference)
from matrix_pdvci.algebraic import protect_diagonal_stretches,PDVCI


def test_near_cancelling_local_and_SAM_gaps_preserve_generator_antihermiticity():
 from matrix_pdvci.product_algebraic import ProductBosonPolynomial,_product_resonance_split
 w=(731.23456789,);offset=16000.1234567
 energies=((offset,offset+w[0]+1e-5),)
 matrix=np.array([[0.,.001],[0.,0.]])
 operator=ProductBosonPolynomial(1,(2,),{
     ((1,),(0,),(0,)):matrix,((0,),(1,),(0,)):matrix.T})
 retained,generator=_product_resonance_split(operator,w,energies,1e-8)
 generator._assert_adjoint(-1)
 forward=generator.coefficients[((1,),(0,),(0,))]
 backward=generator.coefficients[((0,),(1,),(0,))]
 np.testing.assert_array_equal(forward,-backward.conj().T)
 assert not retained.coefficients


def problem():
 mode=harmonic_mode(820.,label='finite',active_size=2,virtual_size=4)
 first=((-20.,(),((0,'q_q_q'),)),(3.,((0,'q'),),((0,'q'),)))
 second=((2.,(),((0,'q_q_q_q'),)),)
 dfirst=((5.,((0,'q2'),),((0,'q'),)),)
 dsecond=((.7,((0,'q2'),),((0,'q_q'),)),)
 props={'mu':(((1.,(),((0,'q'),)),(.3,((0,'q'),),())),(),())}
 return mode,first,second,dfirst,dsecond,props


def matrix_close(left,right,states):
 np.testing.assert_allclose(left.matrix(states).toarray(),right.matrix(states).toarray(),atol=1e-10)


def test_mixed_increment_equals_fresh_reference_in_every_grade():
 m,a,b,da,db,p=problem();w=(1400.,);modes=(m,)
 ref=product_reference_with_accurate_modes(w,modes,a,b,properties=p)
 first=product_coordinate_terms(w,modes,da);second=product_coordinate_terms(w,modes,db)
 new=update_product_reference(ref,first,second)
 full=product_reference_with_accurate_modes(w,modes,a+da,b+db,properties=p)
 states=tuple((i,j)for i in range(4)for j in range(3))
 for x,y in zip(new.transformed.components,full.transformed.components):matrix_close(x,y,states)
 for x,y in zip(new.properties['mu'].components,full.properties['mu'].components):matrix_close(x,y,states)
 matrix_close(new.generator_first,full.generator_first,states)
 matrix_close(new.generator_second,full.generator_second,states)
 assert new.bare.zero is ref.bare.zero and new.transformed.zero is ref.transformed.zero
 assert new.bare_properties is ref.bare_properties
 zero=product_coordinate_terms(w,modes,())
 assert update_product_reference(ref,zero,zero)is ref


def test_second_grade_increment_and_original_stretch_protection():
 m,a,b,da,db,p=problem();w=(1400.,);modes=(m,)
 ref=protect_diagonal_stretches(product_reference_with_accurate_modes(w,modes,a,b,properties=p),(0,))
 zero=product_coordinate_terms(w,modes,())
 new=update_product_reference(ref,zero,product_coordinate_terms(w,modes,db))
 assert new.protected_stretch_modes==(0,)
 assert new.diagonal_protection_version==ref.diagonal_protection_version
 matrix_close(new.generator_first,ref.generator_first,((0,0),(0,1),(1,0)))
 solver=PDVCI(new,((0,0),(0,1),(1,0)),max_states=12)
 before=solver.solve(roots=3,matrix_free=False)
 solver.promote(((1,1),))
 after=solver.solve(roots=3,matrix_free=False)
 assert before.diagnostics['external_state_sums']==after.diagnostics['external_state_sums']==0
 assert before.diagnostics['coefficient_reference_signature']==after.diagnostics['coefficient_reference_signature']


def test_new_mixed_terms_pull_back_through_saved_diagonal_contact():
 from matrix_pdvci.product_algebraic import _product_resonance_split
 m,a,b,da,db,p=problem();w=(1400.,);modes=(m,)
 old=product_reference_with_accurate_modes(w,modes,a,b,properties=p)
 protected=protect_diagonal_stretches(old,(0,))
 diagonal=product_coordinate_terms(w,modes,a[:1])
 _,d1=_product_resonance_split(diagonal,w,old.local_energies_cm,old.resonance_window_cm)
 aa=product_coordinate_terms(w,modes,da);bb=product_coordinate_terms(w,modes,db)
 new=update_product_reference(protected,aa,bb+aa.commutator(d1))
 fresh=product_reference_with_accurate_modes(w,modes,a+da,b+db,properties=p)
 states=tuple((i,j)for i in range(4)for j in range(3))
 for x,y in zip(new.transformed.components,fresh.transformed.components):matrix_close(x,y,states)
 for x,y in zip(new.properties['mu'].components,fresh.properties['mu'].components):matrix_close(x,y,states)


def test_property_selection_can_target_only_ground_state_bands():
 from matrix_pdvci.algebraic_selection import rank_promotions
 from matrix_pdvci import ContractedModeBasis
 import pytest
 e=np.array([0.,700.,1400.,2100.]);q=np.ones((4,4))-np.eye(4)
 m=ContractedModeBasis('local','finite',e,2,4,4,{'identity':np.eye(4),'q':q})
 ref=product_reference_with_accurate_modes((),(m,),((2.,((0,'q'),),()),),(),properties={'mu':(((1.,((0,'q'),),()),),(),())})
 states=((0,),(1,),(2,));vectors=np.eye(3)
 _,audit=rank_promotions(ref,states,vectors,e[:3],states+((3,),),1,property_weight=.01,property_transitions=((0,1),(0,2)))
 assert audit['property_transitions']==((0,1),(0,2))
 with pytest.raises(ValueError,match='transitions'):
  rank_promotions(ref,states,vectors,e[:3],states+((3,),),1,property_transitions=((1,1),))



def test_contraction_transports_each_operator_without_resplitting(monkeypatch):
 from matrix_pdvci.product_algebraic import contract_product_polynomial
 import matrix_pdvci.product_algebraic as owner
 m,a,b,da,db,p=problem();ref=product_reference_with_accurate_modes((1400.,),(m,),a+da,b+db,properties=p)
 rng=np.random.default_rng(31);u=np.linalg.qr(rng.normal(size=(4,4)))[0]
 def forbidden(*args,**kwargs):raise AssertionError('Operator contraction must not recalculate generators')
 monkeypatch.setattr(owner,'_product_resonance_split',forbidden)
 states=tuple((i,j)for i in range(4)for j in range(3));transform=np.kron(u,np.eye(3))
 for old in (ref.transformed,ref.bare,ref.properties['mu']):
  for x in old.components:
   y=contract_product_polynomial(x,u)
   np.testing.assert_allclose(y.matrix(states).toarray(),transform.conj().T@x.matrix(states).toarray()@transform,atol=1e-10)


def test_grouped_contraction_reuses_workspace_and_matches_full_complex_projection():
 from itertools import product
 import pytest
 from matrix_pdvci.product_algebraic import ProductBosonPolynomial,contract_product_polynomial
 rng=np.random.default_rng(814);dims=(2,3,2)
 u=np.linalg.qr(rng.normal(size=(12,4))+1j*rng.normal(size=(12,4)))[0]
 coefficients={}
 for support in ((),(0,),(1,),(0,2),(1,2),(0,1,2)):
  size=int(np.prod([dims[i]for i in support]))
  coefficients[((1,),(0,),support)]=rng.normal(size=(size,size))+1j*rng.normal(size=(size,size))
 original=ProductBosonPolynomial(1,dims,coefficients);workspace={}
 states=tuple((*local,j)for local in product(*(range(n)for n in dims))for j in range(3))
 retained=tuple((i,j)for i in range(4)for j in range(3));embedding=np.kron(u,np.eye(3))
 for operator in (original,original.adjoint()):
  projected=contract_product_polynomial(operator,u,workspace=workspace)
  expected=embedding.conj().T@operator.matrix(states).toarray()@embedding
  np.testing.assert_allclose(projected.matrix(retained).toarray(),expected,atol=1e-12,rtol=1e-12)
 assert len(workspace['layouts'])==5
 altered=u.copy();altered[:,0]*=-1
 with pytest.raises(ValueError,match='another finite basis'):
  contract_product_polynomial(original,altered,workspace=workspace)


def test_coordinate_term_cache_preserves_noncommuting_words_and_coefficients(monkeypatch):
 import matrix_pdvci.product_algebraic as owner
 import matrix_pdvci.runtime as runtime
 from matrix_pdvci.algebraic import coordinate_terms
 m=harmonic_mode(820.,label='finite',active_size=2,virtual_size=4)
 local=((0,'p'),(0,'q'),(0,'p'))
 terms=((.3,local,((1,'q'),(0,'p'),(1,'q'),(0,'q'))),
        (-.2j,local,((0,'p_q'),(1,'q_q'))),
        (.7,local,((0,'q_p'),(1,'q_q'))))
 expected={}
 for coefficient,_,sam in terms:
  for (a,b),value in coordinate_terms(2,[(coefficient,sam)]).coefficients.items():
   key=a,b,(0,);expected[key]=expected.get(key,0)+value*m.operators['p_q_p']
 calls=[]
 def counted(*args,**kwargs):
  calls.append(1);return coordinate_terms(*args,**kwargs)
 monkeypatch.setattr(owner,'coordinate_terms',counted)
 for limit in (64*1024**2,0):
  monkeypatch.setattr(runtime,'coefficient_memory_limit',lambda:limit)
  calls.clear();actual=owner.product_coordinate_terms((1000.,1400.),(m,),terms)
  assert len(calls)==2
  assert set(actual.coefficients)==set(expected)
  for key in expected:np.testing.assert_allclose(actual.coefficients[key],expected[key],atol=1e-12,rtol=1e-12)


def test_matrix_neighbors_use_native_projection_without_scalar_block_expansion():
 from matrix_pdvci.mixed_algebraic import MatrixBosonPolynomial
 rng=np.random.default_rng(905);coefficients={}
 for i in range(3):
  for j in range(3):
   matrix=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5));matrix[::2,1::2]=0
   if i==j:matrix[:,2]=0
   coefficients[((i,0),(0,j))]=matrix
 operator=MatrixBosonPolynomial(2,5,coefficients)
 reference=MatrixBosonPolynomial(2,5,coefficients)
 for state in ((0,0,0),(3,2,1),(4,1,2),(0,0,0)):
  actual=operator.connected_column(state);expected=reference.connected_column_reference(state)
  for row in set(actual)|set(expected):
   np.testing.assert_allclose(actual.get(row,0),expected.get(row,0),atol=1e-12,rtol=1e-12)
 assert 'scalar_blocks' not in operator.__dict__
 assert operator._connected_row_index.cache_info().hits>=1
 empty=MatrixBosonPolynomial(2,8,{((0,0),(2,0)):np.eye(8)})
 assert not empty.connected_column((0,0,0))
 assert 'scalar_blocks' not in empty.__dict__


def test_neighbor_cache_updates_only_promoted_products_and_invalidates_on_operator_change(monkeypatch):
 from matrix_pdvci.algebraic import BosonPolynomial,algebraic_vp2td_reference,coordinate_terms
 w=(1000.,1400.);h1=coordinate_terms(2,((3.,((0,'q'),(1,'q'))),));zero=coordinate_terms(2,())
 ref=algebraic_vp2td_reference(w,h1,zero);solver=PDVCI(ref,((0,0),(1,0)),max_states=20)
 original=BosonPolynomial.connected_column;calls=[]
 def counted(poly,state):
  if poly is solver.reference.bare.first or poly is solver.reference.bare.second:calls.append(state)
  return original(poly,state)
 monkeypatch.setattr(BosonPolynomial,'connected_column',counted)
 def expected():
  neighbors=set()
  for state in solver.states:
   for op in (solver.reference.bare.first,solver.reference.bare.second):neighbors.update(original(op,state))
  return tuple(sorted(neighbors-set(solver.states)))
 assert solver.connected_candidates()==expected();assert len(calls)==2*len(solver.states)
 calls.clear();assert solver.connected_candidates()==expected();assert not calls
 added=solver.promote(((0,1),));assert solver.connected_candidates()==expected();assert len(calls)==2*len(added)
 solver.reference=algebraic_vp2td_reference(w,coordinate_terms(2,((2.,((0,'q'),)),)),zero)
 calls.clear();assert solver.connected_candidates()==expected();assert len(calls)==2*len(solver.states)


def test_coupled_lam_refinement_reuses_saved_SAM_X_and_matches_fresh_same_frame():
 from matrix_pdvci.product_algebraic import (embed_saved_sam_reference,contract_product_polynomial)
 from matrix_pdvci.mixed_algebraic import mixed_vp2td_reference
 from matrix_pdvci.algebraic import GradedBosonOperator
 m,a,b,da,db,p=problem();w=(1400.,);modes=(m,)
 old=protect_diagonal_stretches(product_reference_with_accurate_modes(w,modes,a[:1],b,properties=p),(0,))
 u=np.eye(4)[:,:3]
 props={name:GradedBosonOperator(*(contract_product_polynomial(poly,u)for poly in grades.components))for name,grades in old.bare_properties.items()}
 base=embed_saved_sam_reference(old,(130.,790.,1500.),props)
 first=contract_product_polynomial(product_coordinate_terms(w,modes,da),u)
 second=contract_product_polynomial(product_coordinate_terms(w,modes,db),u)
 new=update_product_reference(base,first,second)
 fresh=mixed_vp2td_reference(w,(130.,790.,1500.),base.bare.first+first,base.bare.second+second,properties=props)
 states=tuple((i,j)for i in range(3)for j in range(3))
 for x,y in zip(new.transformed.components,fresh.transformed.components):matrix_close(x,y,states)
 for x,y in zip(new.properties['mu'].components,fresh.properties['mu'].components):matrix_close(x,y,states)
 assert new.protected_stretch_modes==(0,)
 # Altering the LAM reference leaves each saved pure-SAM X coefficient intact.
 for (alpha,beta,support),matrix in old.transformed.second.coefficients.items():
  if not support:np.testing.assert_allclose(base.transformed.second.coefficients[alpha,beta],matrix[0,0]*np.eye(3))


def test_scalar_saved_SAM_reference_embeds_without_recomputing_X(tmp_path,monkeypatch):
 from matrix_pdvci.algebraic import algebraic_vp2td_reference,coordinate_terms
 from matrix_pdvci.product_algebraic import embed_saved_sam_reference
 from matrix_pdvci.vp2td_input import save_reference,load_reference
 w=(1400.,)
 first=coordinate_terms(1,((9.,((0,'q_q_q'),)),))
 second=coordinate_terms(1,((2.,((0,'q_q_q_q'),)),))
 old=protect_diagonal_stretches(algebraic_vp2td_reference(w,first,second,compact_preparation=False),(0,))
 path=tmp_path/'saved.npz';save_reference(path,old);saved,_=load_reference(path,use_native=False)
 import matrix_pdvci.algebraic as owner
 def forbidden(*a,**k):raise AssertionError('Embedding must reuse the saved SAM X')
 monkeypatch.setattr(owner,'_split_liouvillian',forbidden)
 new=embed_saved_sam_reference(saved,(70.,770.,1490.),{})
 for original,expanded in zip(saved.transformed.components,new.transformed.components):
  for (a,b),value in original.coefficients.items():
   expected=value*np.eye(3)
   if original is saved.transformed.zero and not any(a+b):expected=expected+np.diag((70.,770.,1490.))
   np.testing.assert_allclose(expanded.coefficients[a,b],expected)
 assert new.protected_stretch_modes==(0,)


def test_resonance_closure_obeys_declared_excitation_domain():
 from matrix_pdvci.algebraic import coordinate_terms,algebraic_vp2td_reference
 w=(1000.,1100.)
 first=coordinate_terms(2,((15.,((0,'q'),(1,'q'))),))
 zero=coordinate_terms(2,())
 ref=algebraic_vp2td_reference(w,first,zero,resonance_window_cm=200.,compact_preparation=False)
 assert set(ref.resonance_closure(((2,0),)))=={(2,0),(1,1),(0,2)}
 allowed=((2,0),(1,1))
 solver=PDVCI(ref,((2,0),),resonance_domain=allowed,max_states=2)
 assert set(solver.states)==set(allowed)
 result=solver.solve(roots=2,matrix_free=False)
 assert result.diagnostics['external_state_sums']==0
 import pytest
 with pytest.raises(ValueError,match='finite resonance domain|selected space within max_states'):
  solver.promote(((0,2),))


def test_increment_reuses_saved_property_grades_without_old_BCH(monkeypatch):
 import matrix_pdvci.algebraic as owner
 m,a,b,da,db,p=problem();w=(1400.,);modes=(m,)
 old=product_reference_with_accurate_modes(w,modes,a,b,properties=p)
 fresh=product_reference_with_accurate_modes(w,modes,a+da,b+db,properties=p)
 def forbidden(*a,**k):raise AssertionError('Saved old property BCH must not be rebuilt')
 monkeypatch.setattr(owner,'_forward',forbidden)
 new=update_product_reference(old,product_coordinate_terms(w,modes,da),product_coordinate_terms(w,modes,db))
 states=tuple((i,j)for i in range(4)for j in range(3))
 for x,y in zip(new.properties['mu'].components,fresh.properties['mu'].components):matrix_close(x,y,states)
 assert new.properties['mu'].zero is old.properties['mu'].zero


def test_default_reference_keeps_the_general_owner_when_optional_acceleration_is_absent():
 from matrix_pdvci.algebraic import algebraic_vp2td_reference,coordinate_terms
 first=coordinate_terms(1,((3.,((0,'q_q_q'),)),));second=coordinate_terms(1,((1.,((0,'q_q_q_q'),)),))
 default=algebraic_vp2td_reference((1300.,),first,second)
 general=algebraic_vp2td_reference((1300.,),first,second,compact_preparation=False)
 for a,b in zip(default.transformed.components,general.transformed.components):matrix_close(a,b,((0,),(1,),(2,)))


def test_new_contacts_use_declared_gvpt2_window_without_rebuilding_old_X():
 """A new near-degenerate contact must be retained, not divided by its gap."""
 from matrix_pdvci import ContractedModeBasis
 levels=np.array([0.,1000.,1025.]);coupling=np.zeros((3,3));coupling[1,2]=coupling[2,1]=40.
 mode=ContractedModeBasis('near contact','finite',levels,3,3,3,
     {'identity':np.eye(3),'contact':coupling})
 old=product_reference_with_accurate_modes((),(mode,),resonance_window_cm=1e-8)
 a=product_coordinate_terms((),(mode,),((1.,((0,'contact'),),()),));zero=product_coordinate_terms((),(mode,),())
 first_before={k:v.copy()for k,v in old.transformed.second.coefficients.items()}
 new=update_product_reference(old,a,zero,increment_resonance_window_cm=200.)
 fresh=product_reference_with_accurate_modes((),(mode,),((1.,((0,'contact'),),()),),resonance_window_cm=200.)
 states=((0,),(1,),(2,))
 for x,y in zip(new.transformed.components,fresh.transformed.components):matrix_close(x,y,states)
 assert not new.generator_first.coefficients
 assert new.resonance_window_cm==200. and old.resonance_window_cm==1e-8
 for k,v in first_before.items():np.testing.assert_array_equal(old.transformed.second.coefficients[k],v)
 np.testing.assert_allclose(PDVCI(new,states).solve(roots=3,matrix_free=False).energies_cm,
     np.linalg.eigvalsh(np.diag(levels)+coupling),atol=1e-10)
