"""ARCHITECT-facing exports for the shared operational ZAFF contract."""

from matrix_core.zaff_field_contract import (
    ZAFF_CONSUMERS,
    ZAFF_OPERATIONAL_FIELD_SCHEMA,
    ZaffOperationalFieldContract,
    load_zaff_operational_field,
    require_zaff_consumer,
    write_zaff_operational_field,
)

__all__ = [
    "ZAFF_CONSUMERS",
    "ZAFF_OPERATIONAL_FIELD_SCHEMA",
    "ZaffOperationalFieldContract",
    "load_zaff_operational_field",
    "require_zaff_consumer",
    "write_zaff_operational_field",
]
