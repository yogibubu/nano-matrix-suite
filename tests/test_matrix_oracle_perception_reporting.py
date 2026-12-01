from __future__ import annotations

import numpy as np

from matrix_chem import (
    FrozenPerceptionHandoff,
    FragmentMembership,
    ORACLE_SONIC_CONTRACT_OWNER,
    ORACLE_SONIC_CONTRACT_SCHEMA,
    OracleSonicContract,
    PerceptionHistory,
    PerceptionNoiseModel,
    PerceptionNoiseSettings,
    PrimaryTopology,
    perception_history_fingerprint,
    primary_topology_hash,
    read_oracle_sonic_contract,
    write_oracle_sonic_contract,
)
from matrix_oracle import (
    attach_perception_robustness,
    audit_perception_robustness,
    read_perception_robustness_report,
    write_perception_decision_csv,
    write_perception_robustness_report,
)


def _contract() -> OracleSonicContract:
    fragments = (FragmentMembership("F001", (1,)),)
    topology = PrimaryTopology(
        natoms=1,
        atomic_numbers=(1,),
        bonds=(),
        rings=(),
        fragments=fragments,
        topology_hash=primary_topology_hash((1,), (), (), fragments),
        cycle_rank=0,
        symmetry_permutations=((1,),),
    )
    return OracleSonicContract(
        schema=ORACLE_SONIC_CONTRACT_SCHEMA,
        owner=ORACLE_SONIC_CONTRACT_OWNER,
        primary_topology=topology,
        multicenter_domains=(),
        structural_sites=(),
        auxiliary_contacts=(),
        primitive_candidates=(),
        primary_cycle_rank=0,
        auxiliary_cycle_rank=0,
        provenance="ORACLE_SONIC_CONTRACT_BUILDER@1",
    )


def _audit():
    numbers = (8, 1, 1)
    xyz = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.926627, 0.0))
    )
    settings = PerceptionNoiseSettings(
        PerceptionNoiseModel(
            "NUMERICAL", "BOUND", 3, amplitude_angstrom=1.0e-5
        ),
        perturbation_count=2,
    )
    return audit_perception_robustness(
        numbers, xyz, settings, symmetry_decision="RETAIN"
    )


def test_canonical_json_and_decision_csv_round_trip(tmp_path) -> None:
    audit = _audit()
    report = write_perception_robustness_report(tmp_path / "audit.json", audit)
    csv_path = write_perception_decision_csv(tmp_path / "decisions.csv", audit)
    restored, history, handoff = read_perception_robustness_report(report)
    assert restored == audit
    assert history is None and handoff is None
    assert "stability_fraction" in csv_path.read_text(encoding="utf-8")


def test_audit_history_and_explicit_handoff_are_frozen_in_contract_v2(tmp_path) -> None:
    audit = _audit()
    fingerprint = perception_history_fingerprint(0, (), (), (), ())
    history = PerceptionHistory(0, (), (), (), (), fingerprint)
    handoff = FrozenPerceptionHandoff(
        state_hash=audit.reference_state_hash,
        topology_hash="topology-state",
        accepted_group=audit.strict_group,
        symmetry_decision="RETAIN",
        audit_hash="a" * 64,
        contract_hash="c" * 64,
        stable_frame_count=5,
        provenance="ORACLE_EXPLICIT_HANDOFF@1",
    )
    frozen = attach_perception_robustness(
        _contract(), audit, history=history, handoff=handoff
    )
    target = tmp_path / "frozen.xyzin"
    target.write_text("1\nplaceholder\nH 0 0 0\n", encoding="utf-8")
    write_oracle_sonic_contract(target, frozen)
    restored = read_oracle_sonic_contract(target)
    assert restored == frozen
    assert restored.robustness_audit.handoff_status == "FROZEN_EXPLOITATION"
    assert restored.perception_history.fingerprint == fingerprint
    assert len(restored.chemical_policy_sha256) == 64
    PrimaryTopology,
    primary_topology_hash,
