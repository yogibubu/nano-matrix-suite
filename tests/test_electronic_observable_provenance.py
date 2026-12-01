import pytest

from matrix_core import (
    ElectronicObservableCompleteness,
    ElectronicObservableKind,
    ElectronicObservableOwner,
    ElectronicObservableProvenance,
)


def test_shared_electronic_observable_provenance_is_typed_and_stable() -> None:
    provenance = ElectronicObservableProvenance(
        owner="APOC",
        observable="CM5",
        completeness="COMPLETE",
        source=" APOC CM5 full molecule ",
    )

    assert provenance.owner is ElectronicObservableOwner.APOC
    assert provenance.observable is ElectronicObservableKind.CM5
    assert provenance.completeness is ElectronicObservableCompleteness.COMPLETE
    assert provenance.to_record() == {
        "owner": "APOC",
        "observable": "CM5",
        "completeness": "COMPLETE",
        "source": "APOC CM5 full molecule",
    }
    with pytest.raises(ValueError, match="requires a source"):
        ElectronicObservableProvenance(
            owner="ORACLE",
            observable="PAULING_ESTIMATE",
            completeness="FALLBACK_COMPLETE",
            source=" ",
        )


def test_apoc_oracle_and_architect_share_one_owner_type() -> None:
    from matrix_apoc import APOC_CM5_PROVENANCE, APOC_MAYER_PROVENANCE
    from matrix_architect import ElectronicObservableOwner as ArchitectOwner
    from matrix_oracle import (
        ORACLE_ELECTRONEGATIVITY_PROVENANCE,
        ORACLE_PAULING_PROVENANCE,
    )

    assert ArchitectOwner is ElectronicObservableOwner
    assert APOC_CM5_PROVENANCE.owner is ElectronicObservableOwner.APOC
    assert APOC_MAYER_PROVENANCE.observable is ElectronicObservableKind.MAYER
    assert (
        ORACLE_ELECTRONEGATIVITY_PROVENANCE.completeness
        is ElectronicObservableCompleteness.FALLBACK_COMPLETE
    )
    assert ORACLE_PAULING_PROVENANCE.owner is ElectronicObservableOwner.ORACLE
