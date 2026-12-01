"""Independent checks of incremental subtraction, parameter sharing and derivatives."""
from dataclasses import asdict
from itertools import combinations, product

import numpy as np
import pytest

from matrix_zaff.incremental import (
    CutSamples, IncrementalPotential, InternalCoordinate, fit_incremental_potential,
)
from matrix_architect.incremental_internal import run_incremental_internal_protocol, REQUEST_SCHEMA


def samples(axes, function, points=7, maximum_order=3):
    reference=np.array([c.reference for c in axes])
    cuts=[]
    for order in range(1,min(maximum_order,len(axes))+1):
        for support in combinations(range(len(axes)),order):
            values=np.array(list(product(*(np.linspace(*axes[i].interval,points) for i in support))))
            full=np.broadcast_to(reference,(len(values),len(axes))).copy()
            full[:,support]=values
            cuts.append(CutSamples(support,values,np.array([function(q) for q in full])))
    return cuts


def angle_axes(n=3):
    return tuple(InternalCoordinate(str(i),"cosine_angle",1.5,(.8,2.2),degree=2) for i in range(n))


def true_energy(q):
    z=np.cos(q)-np.cos(1.5)
    return (3+sum(.2*z+.1*z*z)+.03*z[0]*z[1]+.01*z[1]**2*z[2]
            +.007*z[0]*z[1]*z[2])


def test_three_coordinate_increment_is_irreducible_and_lower_orders_are_frozen():
    axes=angle_axes()
    cuts=samples(axes,true_energy)
    one,_=fit_incremental_potential(axes,3,cuts[:3])
    two,_=fit_incremental_potential(axes,3,cuts[:-1])
    full,report=fit_incremental_potential(axes,3,cuts)
    assert full.terms[:len(one.terms)]==one.terms
    assert full.terms[:len(two.terms)]==two.terms
    q=np.array([1.13,1.64,1.94])
    assert full.energy(q)==pytest.approx(true_energy(q),abs=2e-13)
    triple=sum(t.coefficient*np.prod([axes[i].features(q[i],coupling=True)[k] for i,k in t.factors])
               for t in full.terms if len(t.factors)==3)
    z=np.cos(q)-np.cos(1.5)
    assert triple==pytest.approx(.007*np.prod(z),abs=1e-13)
    assert [row["order"] for row in report]==[1,2,3]
    for i in range(3):
        anchor=q.copy()
        anchor[i]=1.5
        val=sum(t.coefficient*np.prod([axes[j].features(anchor[j],coupling=True)[k]
                                     for j,k in t.factors])
                for t in full.terms if len(t.factors)==3)
        assert val==0.


def test_equivalence_shares_parameters_preserving_distinct_coordinates_and_couplings():
    axes=tuple(InternalCoordinate(str(i),"inverse_distance",1.1,(.8,1.5),degree=4,switch=(1.6,2.5)) for i in range(2))
    def source(q):
        u=1/np.asarray(q)-1/1.1
        return sum(.5*u*u+.01*u**4)+.1*u[0]*u[1]+.07*(u[0]**2*u[1]+u[1]**2*u[0])
    model,_=fit_incremental_potential(axes,0,samples(axes,source,maximum_order=2),
                                    coordinate_permutations=((1,0),))
    coefficients={t.factors:t.coefficient for t in model.terms}
    for k in range(4):
        assert coefficients[((0,k),)]==coefficients[((1,k),)]
    q=[1.03,1.19]
    assert model.energy(q)==pytest.approx(source(q),abs=1e-12)
    assert model.energy(q)==pytest.approx(model.energy(q[::-1]),abs=1e-14)
    assert abs(model.hessian([1.1,1.1])[0,1])>.01
    copy=IncrementalPotential.from_dict(model.to_dict())
    assert copy.energy(q)==model.energy(q)
    assert len(copy.coordinates)==2


def test_cyclic_equivalence_retains_different_pair_orbits():
    axes=tuple(InternalCoordinate(str(i),"cosine_angle",1.5,(.8,2.2),degree=1) for i in range(4))
    def source(q):
        z=np.cos(q)-np.cos(1.5)
        return sum(z*z*0)+sum(z)+.2*sum(z[i]*z[(i+1)%4] for i in range(4))+.7*(z[0]*z[2]+z[1]*z[3])
    model,_=fit_incremental_potential(axes,0,samples(axes,source,5,2),
                                    coordinate_permutations=((1,2,3,0),))
    c={t.factors:t.coefficient for t in model.terms}
    assert c[((0,0),(1,0))]==pytest.approx(.2)
    assert c[((0,0),(2,0))]==pytest.approx(.7)


def test_derivatives_through_fourth_order_use_physical_units():
    coordinate=InternalCoordinate("R","inverse_distance",1.,(.6,2.),degree=4)
    r=1.23
    1/r-1
    assert coordinate.features(r,derivative=1)[0]==pytest.approx(-1/r**2)
    assert coordinate.features(r,derivative=4)[0]==pytest.approx(24/r**5)
    axes=angle_axes()
    model,_=fit_incremental_potential(axes,3,samples(axes,true_energy))
    q=np.array([1.1,1.7,1.9])
    step=1e-5
    for i in range(3):
        e=np.eye(3)[i]*step
        assert model.gradient(q)[i]==pytest.approx((true_energy(q+e)-true_energy(q-e))/(2*step),abs=1e-10)
        numerical=(model.gradient(q+e)-model.gradient(q-e))/(2*step)
        np.testing.assert_allclose(model.hessian(q)[:,i],numerical,atol=1e-10)
    expected=-.007*np.sin(q[0])*np.sin(q[1])*np.sin(q[2])
    assert model.derivative(q,(1,1,1))==pytest.approx(expected,abs=1e-12)


def test_fourier_periodicity_and_switch_jets():
    torsion=InternalCoordinate("D","periodic",0.,(-np.pi,np.pi),degree=3)
    for derivative in range(5):
        np.testing.assert_allclose(torsion.features(-np.pi,derivative=derivative),
                                   torsion.features(np.pi,derivative=derivative),atol=2e-13)
    bond=InternalCoordinate("R","inverse_distance",1.,(.6,3.),degree=4,switch=(1.5,2.5))
    for derivative in range(5):
        np.testing.assert_allclose(bond.features(2.5,derivative=derivative,coupling=True),0)
        np.testing.assert_allclose(bond.features(1.5,derivative=derivative,coupling=True),
                                   bond.features(1.5,derivative=derivative),atol=1e-13)
    with pytest.raises(ValueError,match="acquired"):
        bond.features(3.01)


def test_missing_lower_cut_and_rank_deficiency_stop_fitting():
    axes=angle_axes()
    cuts=samples(axes,true_energy)
    with pytest.raises(ValueError,match="one-coordinate"):
        fit_incremental_potential(axes,3,cuts[1:])
    with pytest.raises(ValueError,match="lower-order"):
        fit_incremental_potential(axes,3,[*cuts[:3],cuts[-1]])
    bad=CutSamples((0,),np.array([[1.5]]),np.array([3.]))
    with pytest.raises(ValueError,match="undetermined"):
        fit_incremental_potential(axes[:1],3,[bad])


def test_owner_requires_independent_controls_and_keymaker_dispatch(tmp_path):
    axes=angle_axes()
    cuts=samples(axes,true_energy)
    controls=[]
    for sample in cuts:
        q=np.array([c.reference for c in axes])
        q[list(sample.coordinates)]=[1.11+.17*i for i in sample.coordinates]
        controls.append(dict(values=q.tolist(),energy=true_energy(q)))
    request=dict(schema=REQUEST_SCHEMA,coordinates=[asdict(c) for c in axes],
                 energy_reference=3,cuts=[dict(coordinates=list(c.coordinates),values=c.values.tolist(),
                                              energies=c.energies.tolist()) for c in cuts],
                 controls=controls,source_sha256="a"*64,maximum_total_degree=4,
                 maximum_parameters=200,maximum_samples=5000,energy_tolerance_hartree=1e-10,
                 output_path=str(tmp_path/"field.json"))
    result=run_incremental_internal_protocol(request)
    assert result["status"]=="qualified"
    assert (tmp_path/"field.json").is_file()
    request["controls"][0]["values"]=cuts[0].values[0].tolist()+[1.5,1.5]
    with pytest.raises(ValueError,match="duplicates"):
        run_incremental_internal_protocol(request)


def test_equivalence_cannot_mix_physical_coordinate_families():
    axes=(InternalCoordinate("R","inverse_distance",1.,(.8,1.2)),
          InternalCoordinate("A","cosine_angle",1.,(.8,1.2)))
    with pytest.raises(ValueError,match="share form"):
        IncrementalPotential(axes,0,(),permutations=((1,0),))


def test_radial_couplings_require_a_declared_dissociation_switch():
    from matrix_zaff.incremental import IncrementalTerm
    axes=tuple(InternalCoordinate(str(i),"inverse_distance",1.,(.8,1.5)) for i in range(2))
    with pytest.raises(ValueError,match="dissociation switches"):
        IncrementalPotential(axes,0,[IncrementalTerm(((0,0),(1,0)),1.)])
