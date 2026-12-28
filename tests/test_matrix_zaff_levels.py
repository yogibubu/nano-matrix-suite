from __future__ import annotations

import numpy as np
import pytest

from matrix_zaff import (
    SynthonDescriptor,
    compile_gfnff_synthon_torsion,
    load_gfnff_parameter_bundle,
    synthon_type_key,
    zaff_level,
    zaff_level_manifest,
)


def _descriptor(z: int, charge: float, coordination: float, pi: float) -> SynthonDescriptor:
    return SynthonDescriptor(
        z,
        (
            charge,
            coordination,
            4.0 if pi < 0.2 else 3.0,
            0.76,
            1.2,
            0.5,
            0.1,
            0.05,
            3.0,
            pi,
            0.0,
        ),
    )


def test_zaff_level_manifest_defines_normative_five_level_hierarchy() -> None:
    manifest = zaff_level_manifest()
    assert [item["id"] for item in manifest["levels"]] == [
        "ZAFF0", "ZAFF1", "ZAFF2", "ZAFF3", "ZAFF4"
    ]
    assert zaff_level("ZAFF-fast")["id"] == "ZAFF0"
    assert zaff_level("FAST")["id"] == "ZAFF0"
    assert zaff_level("Z0")["id"] == "ZAFF0"
    assert zaff_level("Z3")["id"] == "ZAFF3"
    assert zaff_level("ZAFF-full")["id"] == "ZAFF4"
    shared = manifest["zaff0_zaff1_functional_contract"]
    assert shared["identical_functional_forms"] is True
    assert manifest["levels"][0]["functional_basis"] == shared["basis_id"]
    assert manifest["levels"][1]["functional_basis"] == shared["basis_id"]
    assert manifest["electronic_reference"] == {
        "backend": "any validated QM code through APOC",
        "method": "PBE0",
        "basis": "def2-TZVP",
        "population_owner": "APOC",
        "observables": ["intrinsic_CM5", "Mayer_bond_orders", "atomic_synthons"],
        "reason": (
            "PBE0 has one functional definition across codes; def2-TZVP balances cost and accuracy"
        ),
    }


def test_legacy_level_manifest_migrates_without_silent_zaff4_promotion() -> None:
    from matrix_zaff import migrate_zaff_level_manifest

    payload = {
        "schema": "matrix.zaff.level_manifest.v1",
        "levels": [
            {"id": "ZAFF-fast", "extends": None},
            {"id": "ZAFF0", "extends": "ZAFF-fast"},
            {"id": "ZAFF1", "extends": "ZAFF0"},
            {"id": "ZAFF2", "extends": "ZAFF1"},
        ],
    }
    migrated = migrate_zaff_level_manifest(payload)
    assert [item["id"] for item in migrated["levels"]] == [f"ZAFF{i}" for i in range(5)]
    assert migrated["levels"][-1]["availability"] == "REQUIRES_NEW_CERTIFICATION"


def test_gfnff_bundle_contains_torsional_atomic_priors() -> None:
    bundle = load_gfnff_parameter_bundle()
    assert bundle.torsion_central.shape == (86,)
    assert bundle.torsion_terminal.shape == (86,)
    assert np.all(np.isfinite(bundle.torsion_central))
    assert np.all(np.isfinite(bundle.torsion_terminal))


def test_synthon_torsion_compiles_charge_and_coordination_into_fixed_type_rule() -> None:
    descriptors = (
        _descriptor(1, 0.10, 1.0, 0.0),
        _descriptor(6, -0.10, 4.0, 0.0),
        _descriptor(6, -0.08, 4.0, 0.0),
        _descriptor(1, 0.08, 1.0, 0.0),
    )
    record = compile_gfnff_synthon_torsion(
        descriptors,
        (0, 1, 2, 3),
        central_bond_order=1.0,
        reference_coordinates_angstrom=np.asarray(
            [[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [2.63, 0.0, 0.0], [3.72, 0.1, 0.0]]
        ),
    )
    assert record is not None
    assert record["runtime_parameterization"] == (
        "FOUR_SYNTHON_LOOKUP_NO_SEPARATE_CHARGE_OR_COORDINATION_SCALING"
    )
    assert record["synthon_types"] == [synthon_type_key(item) for item in descriptors]
    assert record["terms"]
    changed = list(descriptors)
    changed[1] = _descriptor(6, -0.30, 4.0, 0.0)
    assert synthon_type_key(changed[1]) != record["synthon_types"][1]


def test_synthon_torsion_rot1_requires_sp3_terminal_atoms() -> None:
    def descriptor_with_domains(
        z: int, charge: float, coordination: float, domains: float
    ) -> SynthonDescriptor:
        base = _descriptor(z, charge, coordination, 0.0)
        values = list(base.values)
        values[2] = domains
        return SynthonDescriptor(z, tuple(values))

    hydrogen_terminated = (
        descriptor_with_domains(1, 0.10, 1.0, 1.0),
        _descriptor(8, -0.10, 2.0, 0.0),
        _descriptor(8, -0.08, 2.0, 0.0),
        descriptor_with_domains(1, 0.08, 1.0, 1.0),
    )
    record = compile_gfnff_synthon_torsion(
        hydrogen_terminated,
        (0, 1, 2, 3),
        central_bond_order=1.0,
        reference_coordinates_angstrom=np.asarray(
            [[0.0, 0.8, 0.0], [0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [1.45, -0.8, 0.0]]
        ),
    )
    assert record is not None
    assert not any(int(term["periodicity"]) == 1 for term in record["terms"])
    assert [int(term["periodicity"]) for term in record["terms"]] == [2]
    assert float(record["terms"][0]["phase_radian"]) == pytest.approx(0.0)

    carbon_terminated = (
        _descriptor(6, 0.05, 4.0, 0.0),
        _descriptor(6, -0.05, 4.0, 0.0),
        _descriptor(6, -0.04, 4.0, 0.0),
        _descriptor(6, 0.04, 4.0, 0.0),
    )
    record = compile_gfnff_synthon_torsion(
        carbon_terminated,
        (0, 1, 2, 3),
        central_bond_order=1.0,
        reference_coordinates_angstrom=np.asarray(
            [[-1.5, 0.8, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, -0.8, 0.0]]
        ),
    )
    assert record is not None
    assert any(int(term["periodicity"]) == 1 for term in record["terms"])
    assert all(
        float(term["phase_radian"]) == pytest.approx(np.pi)
        for term in record["terms"]
        if int(term["periodicity"]) in {1, 3}
    )



def test_fractional_mayer_order_does_not_replace_sigma_rotor():
    descriptors=(
        _descriptor(1,.1,1.,0.),_descriptor(6,-.1,4.,0.),
        _descriptor(6,-.08,4.,0.),_descriptor(1,.08,1.,0.))
    xyz=np.array([[0.,.8,0.],[0.,0.,0.],[1.5,0.,0.],[1.5,-.8,.3]])
    records=[compile_gfnff_synthon_torsion(descriptors,(0,1,2,3),
        central_bond_order=bo,reference_coordinates_angstrom=xyz) for bo in (1.,1.+1.e-8,1.05)]
    for record in records:
        sigma=[t for t in record['terms'] if t['channel']=='sigma']
        assert len(sigma)==1 and sigma[0]['periodicity']==3
        assert record['central_coordination']==[4.,4.]
    assert records[1]['terms'][0]['amplitude_hartree']==pytest.approx(records[0]['terms'][0]['amplitude_hartree'],rel=1.e-10)


def test_pi_channel_weight_is_continuous_without_rot1_cutoff_jump():
    descriptors=tuple(_descriptor(6,q,4.,0.) for q in (.05,-.05,-.04,.04))
    xyz=np.array([[0.,.8,0.],[0.,0.,0.],[1.5,0.,0.],[1.5,-.8,.3]])
    def spectrum(bo):
        record=compile_gfnff_synthon_torsion(descriptors,(0,1,2,3),central_bond_order=bo,reference_coordinates_angstrom=xyz)
        return {t['channel']:t for t in record['terms']}
    a,b=spectrum(1.35-1.e-8),spectrum(1.35+1.e-8)
    assert a.keys()==b.keys()
    assert a['pi']['periodicity']==b['pi']['periodicity']==2
    wide_a,wide_b=spectrum(1.35-1.e-6),spectrum(1.35+1.e-6)
    for key in a:
        small=b[key]['amplitude_hartree']-a[key]['amplitude_hartree']
        wide=wide_b[key]['amplitude_hartree']-wide_a[key]['amplitude_hartree']
        assert small/wide==pytest.approx(.01,rel=1.e-3)
    double=spectrum(2.)
    assert abs(double['sigma']['amplitude_hartree']) < abs(double['pi']['amplitude_hartree'])*1.e-6



def test_explicit_oracle_rule_is_consumed_without_reclassification(monkeypatch):
    import matrix_chem.topology.torsion_policy as policy
    descriptors=(
        _descriptor(1,.1,1.,0.),_descriptor(6,-.1,4.,0.),
        _descriptor(6,-.08,4.,0.),_descriptor(1,.08,1.,0.))
    rule=policy.torsion_chemical_rule((6,6),(4,4),(4,4),(0,0),central_bond_order=1.05)
    rule.update(owner='ORACLE',central_bond=[1,2],atoms=[0,1,2,3],terminal_saturated_centres=[False,False])
    def forbidden(*args,**kwargs):
        raise AssertionError('ZAFF must not reclassify the supplied ORACLE record')
    monkeypatch.setattr(policy,'torsion_chemical_rule',forbidden)
    record=compile_gfnff_synthon_torsion(descriptors,(0,1,2,3),central_bond_order=1.05,
        reference_coordinates_angstrom=np.array([[0.,.8,0.],[0.,0.,0.],[1.5,0.,0.],[1.5,-.8,.3]]),torsion_rule=rule)
    assert record['torsion_chemical_rule']==rule
    assert record['sigma_periodicity_source']=='ORACLE'
    bad=dict(rule,central_bond_order=1.1)
    with pytest.raises(ValueError,match='frozen ORACLE'):
        compile_gfnff_synthon_torsion(descriptors,(0,1,2,3),central_bond_order=1.05,
            reference_coordinates_angstrom=np.zeros((4,3)),torsion_rule=bad)


def test_oracle_torsion_policy_uses_coordination_and_shared_soft_threshold():
    from matrix_chem.topology.torsion_policy import torsion_chemical_rule
    tetra=torsion_chemical_rule((6,6),(4,4),(4,4),(0,0),central_bond_order=1.05)
    trigonal=torsion_chemical_rule((6,6),(3,3),(3,3),(.5,.5),central_bond_order=1.05)
    assert tetra['sigma_periodicity']==3
    assert trigonal['sigma_periodicity']==1
    assert tetra['substituent_counts']==[3,3]
    assert trigonal['substituent_counts']==[2,2]
    assert tetra['soft'] and trigonal['soft']
    stiff=torsion_chemical_rule((6,6),(4,4),(4,4),(0,0),central_bond_order=1.25)
    assert not stiff['soft']
    assert stiff['sigma_periodicity']==tetra['sigma_periodicity']
    covalent_four=torsion_chemical_rule((6,6),(4,4),(3,3),(.8,.8),central_bond_order=1.8)
    assert covalent_four['sigma_periodicity']==tetra['sigma_periodicity']
    assert covalent_four['pi_weight']>tetra['pi_weight']
