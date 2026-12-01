"""Public artifact-contract tests for EPOC."""

import importlib
import warnings

from matrix_epoc.contracts import (
    EPOC_BOUNDARY_SCHEMA,
    EPOC_CONFINEMENT_SCHEMA,
    EPOC_EVALUATION_SCHEMA,
    EPOC_REACTION_FIELD_SCHEMA,
    EPOC_SCHEMAS,
    LEGACY_ZAFF_CPCM_SCHEMA,
    LEGACY_ZAFF_VDW_CONFINEMENT_SCHEMA,
)
import numpy as np


def test_epoc_owns_a_small_disjoint_schema_family() -> None:
    assert EPOC_SCHEMAS == (
        EPOC_BOUNDARY_SCHEMA,
        EPOC_REACTION_FIELD_SCHEMA,
        EPOC_CONFINEMENT_SCHEMA,
        EPOC_EVALUATION_SCHEMA,
    )
    assert len(set(EPOC_SCHEMAS)) == 4
    assert all(schema.startswith("matrix.epoc.") for schema in EPOC_SCHEMAS)


def test_epoc_writers_emit_new_schemas_and_read_legacy_records() -> None:
    from matrix_epoc.cpcm import (
        CPCMConfinement,
        cpcm_confinement_from_record,
        cpcm_confinement_to_record,
    )
    from matrix_epoc.confinement import (
        EllipsoidalVdwConfinement,
        vdw_confinement_from_record,
        vdw_confinement_to_record,
    )

    cavity = CPCMConfinement(np.zeros(3), np.full(3, 5.0), np.eye(3))
    reaction_record = cpcm_confinement_to_record(cavity)
    assert reaction_record["schema"] == EPOC_REACTION_FIELD_SCHEMA
    legacy_reaction_record = dict(reaction_record, schema=LEGACY_ZAFF_CPCM_SCHEMA)
    assert cpcm_confinement_from_record(legacy_reaction_record).shape == "SPHERE"

    confinement = EllipsoidalVdwConfinement(
        np.zeros(3),
        np.full(3, 5.0),
        np.eye(3),
        {"X": (0.001, 0.8, 0.7)},
        {"X": ((0.002, 1.0, 0.5),)},
        2.0,
    )
    confinement_record = vdw_confinement_to_record(confinement)
    assert confinement_record["schema"] == EPOC_CONFINEMENT_SCHEMA
    legacy_confinement_record = dict(
        confinement_record, schema=LEGACY_ZAFF_VDW_CONFINEMENT_SCHEMA
    )
    restored = vdw_confinement_from_record(legacy_confinement_record)
    np.testing.assert_allclose(restored.semiaxes_bohr, 5.0)


def test_legacy_zaff_module_is_an_explicit_deprecated_facade() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import matrix_zaff.cpcm as legacy_cpcm

        importlib.reload(legacy_cpcm)
    assert any(
        "import matrix_epoc.cpcm" in str(item.message)
        and issubclass(item.category, DeprecationWarning)
        for item in caught
    )
