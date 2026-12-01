from itertools import product

import numpy as np
import pytest

from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_independent_modes import harmonic_mode_states
from matrix_trinity.local_quadratic import build_local_quadratic_model
from matrix_trinity.vibronic_common_basis import (
    CommonCoordinateBlock, common_product_overlaps,
    factorized_common_coordinate_rate, selected_quadratic_dressing,
    quadratic_overlap_orders,
)


def block(mode, angle=.4, tier='diagonal'):
    basis=np.arange(3)[:,None]
    rotation=np.array([[np.cos(angle),-np.sin(angle),0],
                       [np.sin(angle),np.cos(angle),0],[0,0,1.]])
    initial=FiniteVibrationalStates(basis,np.array([50.,151.,254.]),np.eye(3),np.array([100.]),{})
    final=FiniteVibrationalStates(basis,np.array([53.,148.,260.]),rotation,np.array([100.]),{})
    return CommonCoordinateBlock((mode,),initial,final,'shared orthonormal chart',tier)


def test_overlaps_use_common_rows_and_complex_phases():
    b=block(0)
    state=b.final
    reordered=FiniteVibrationalStates(state.basis[::-1],state.energies_cm,
        state.eigenvectors[::-1]*1j,state.frequencies_cm,{})
    c=CommonCoordinateBlock((0,),b.initial,reordered,b.reference_id,'diagonal')
    np.testing.assert_allclose(c.overlaps(np.arange(3),np.arange(3)),
                               reordered.eigenvectors[::-1].conj().T)
    bad=FiniteVibrationalStates(state.basis,state.energies_cm,state.eigenvectors,np.array([101.]),{})
    with pytest.raises(ValueError):CommonCoordinateBlock((0,),b.initial,bad,b.reference_id,'diagonal')
    with pytest.raises(ValueError):common_product_overlaps([b,b],[[0,0]],[[0,0]])


def test_positive_convolution_encloses_explicit_product_and_refines():
    harmonic=harmonic_mode_states(120.,maximum_quanta=2)
    blocks=[block(0),block(1,.7),CommonCoordinateBlock((2,),harmonic,harmonic,
        'shared orthonormal chart','harmonic')]
    rows=np.array(list(product(range(3),repeat=3)))
    weights=abs(common_product_overlaps(blocks,[[0,0,0]],rows)[:,0])**2
    gap=-120.;sigma=15.;coupling=[1e-5]
    mismatch=sum(b.initial.energies_cm[0] for b in blocks)-gap-sum(
        b.final.energies_cm[rows[:,i]] for i,b in enumerate(blocks))
    exact=GOLDEN_RULE_FACTOR*1e-10*np.dot(weights,np.exp(-.5*(mismatch/sigma)**2))/(sigma*np.sqrt(2*np.pi))
    bounds=[]
    for delta in (2.,.2):
        result=factorized_common_coordinate_rate(blocks,initial_levels=[0,0,0],
            electronic_gap_cm=gap,coupling_hartree=coupling,gaussian_sigma_cm=sigma,
            bin_width_cm=delta,tail_tolerance_s_1=1e-9)
        assert result['lower_rate_s_1']<=exact<=result['upper_rate_s_1']
        bounds.append(result['absolute_error_bound_s_1'])
    assert bounds[1]<bounds[0]/5
    with pytest.raises(MemoryError):
        factorized_common_coordinate_rate(blocks,initial_levels=[0,0,0],electronic_gap_cm=gap,
            coupling_hartree=coupling,gaussian_sigma_cm=sigma,bin_width_cm=.2,maximum_workspace_bytes=1)


def model(scale):
    return build_local_quadratic_model([0.,100.,230.],{},
        {(0,1):2*scale,(0,2):3*scale,(1,2):4*scale},
        frequency_tolerance_cm=100.,mixing_weight_tolerance=.49)


def test_external_quadratic_wavefunctions_converge_at_third_order():
    errors=[]
    for scale in (1.,.5,.25):
        result=selected_quadratic_dressing(model(scale))
        u0,u1,u2=result['wavefunction_orders']
        np.testing.assert_allclose(u0.T@u1+u1.T@u0,0.,atol=1e-15)
        np.testing.assert_allclose(u0.T@u2+u2.T@u0+u1.T@u1,0.,atol=1e-15)
        h=np.diag([0.,100.,230.])+scale*np.array([[0,2,3],[2,0,4],[3,4,0]])
        e,v=np.linalg.eigh(h);v*=np.sign(np.diag(v))
        errors.append(np.max(abs(v-u0-u1-u2)))
    assert errors[0]/errors[1]>7
    assert errors[1]/errors[2]>7
    overlap=quadratic_overlap_orders(model(.3),model(.3),np.eye(3))['overlap_amplitude_orders']
    np.testing.assert_allclose(overlap[0],np.eye(3),atol=1e-15)
    np.testing.assert_allclose(overlap[1],0,atol=1e-15)
    np.testing.assert_allclose(overlap[2],0,atol=1e-15)


def test_resonant_polyad_and_induced_resonance():
    m=build_local_quadratic_model([0.,1.,200.],{}, {(0,1):5.,(1,2):.1})
    result=selected_quadratic_dressing(m)
    assert m.polyads==((0,1),)
    u0,u1,u2=result['wavefunction_orders']
    np.testing.assert_allclose(u0.T@u2+u2.T@u0+u1.T@u1,0,atol=1e-14)
    m=build_local_quadratic_model([0.,0.,100.],{}, {(0,2):.1,(1,2):.1})
    with pytest.raises(ValueError,match='induced'):selected_quadratic_dressing(m)


def test_twenty_seven_modes_without_product_enumeration():
    blocks=[block(i,.15) for i in range(27)]
    # Identical finite independent modes have an exact binomial spectrum.
    from math import comb
    probability=np.sin(.15)**2
    n=np.arange(28)
    weights=np.array([comb(27,int(k)) for k in n])*probability**n*(1-probability)**(27-n)
    gap=-500.;sigma=30.
    mismatch=27*(50.-53.)-gap-95*n
    exact=GOLDEN_RULE_FACTOR*1e-10*np.dot(weights,np.exp(-.5*(mismatch/sigma)**2))/(sigma*np.sqrt(2*np.pi))
    result=factorized_common_coordinate_rate(blocks,initial_levels=[0]*27,
        electronic_gap_cm=gap,coupling_hartree=[1e-5],gaussian_sigma_cm=sigma,
        bin_width_cm=.1,tail_tolerance_s_1=1e-9)
    assert result['lower_rate_s_1']<=exact<=result['upper_rate_s_1']
    assert not result['diagnostics']['full_product_basis_constructed']


def test_multiple_coupled_blocks_with_diagonal_and_harmonic_spectators():
    blocks=[]
    for modes,scale in (((0,1),1.),((2,3),1.4)):
        basis=np.array([[0,0],[1,0],[0,1]])
        # Mixing both one-quantum excitations makes this a coupled 2D block.
        vectors,_=np.linalg.qr(np.array([[1.,.2,.4],[.3,1.,.5],[.2,.4,1.]]))
        frequency=np.array([100.,140.])*scale
        initial=FiniteVibrationalStates(basis,np.array([120.,225.,266.])*scale,
                                       np.eye(3),frequency,{})
        final=FiniteVibrationalStates(basis,np.array([123.,220.,274.])*scale,
                                     vectors,frequency,{})
        blocks.append(CommonCoordinateBlock(modes,initial,final,
                      'shared orthonormal chart','coupled'))
    blocks.append(block(4,.3))
    harmonic=harmonic_mode_states(80.,maximum_quanta=2)
    blocks.append(CommonCoordinateBlock((5,),harmonic,harmonic,
                  'shared orthonormal chart','harmonic'))
    rows=np.array(list(product(range(3),repeat=4)))
    overlaps=common_product_overlaps(blocks,[[0]*4],rows)[:,0]
    explicit=np.array([np.prod([b.final.eigenvectors[0,j].conjugate()
                      for b,j in zip(blocks,row)]) for row in rows])
    np.testing.assert_allclose(overlaps,explicit,atol=1e-15)
    gap=-230.;sigma=20.
    mismatch=sum(b.initial.energies_cm[0] for b in blocks)-gap-sum(
        b.final.energies_cm[rows[:,i]] for i,b in enumerate(blocks))
    exact=GOLDEN_RULE_FACTOR*1e-10*np.dot(abs(explicit)**2,
        np.exp(-.5*(mismatch/sigma)**2))/(sigma*np.sqrt(2*np.pi))
    result=factorized_common_coordinate_rate(blocks,initial_levels=[0]*4,
        electronic_gap_cm=gap,coupling_hartree=[1e-5],gaussian_sigma_cm=sigma,
        bin_width_cm=.1,tail_tolerance_s_1=1e-9)
    assert result['lower_rate_s_1']<=exact<=result['upper_rate_s_1']
    assert result['diagnostics']['tiers']==['coupled','coupled','diagonal','harmonic']
