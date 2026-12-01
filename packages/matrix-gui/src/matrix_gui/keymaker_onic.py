"""Immutable ONIC routing contracts owned by the KEYMAKER coordinator.

KEYMAKER selects the task orientation and records the SMITH artifact identity.
It never evaluates, transforms or rebuilds coordinate rows; SMITH owns the
chart and LINK consumes it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


KEYMAKER_ONIC_HANDOFF_SCHEMA = "matrix.keymaker.onic_handoff.v1"
KEYMAKER_ONIC_TAXONOMY = ("TONIC", "CONIC", "SONIC")
KEYMAKER_SCIENTIFIC_PATHS = (
    "exploration",
    "transition_state_search",
    "minimum",
    "transition_state",
)
KEYMAKER_EXPLOITATION_PATHS = ("minimum", "transition_state")


@dataclass(frozen=True)
class KeymakerOnicRoute:
    menu: str
    orientation: str
    artifact_role: str
    purpose: str
    core: str = "ONIC"

    def __post_init__(self) -> None:
        if self.orientation not in KEYMAKER_ONIC_TAXONOMY:
            raise ValueError(f"unsupported KEYMAKER ONIC orientation: {self.orientation}")


_ROUTES = {
    "exploration": KeymakerOnicRoute(
        menu="exploration",
        orientation="CONIC",
        artifact_role="definitive_geometry",
        purpose="continuous_exploration",
    ),
    "exploitation": KeymakerOnicRoute(
        menu="exploitation",
        orientation="SONIC",
        artifact_role="seed_geometry",
        purpose="symmetry_oriented_exploitation",
    ),
}

_SCIENTIFIC_PATH_ROUTES = {
    "exploration": _ROUTES["exploration"],
    "transition_state_search": KeymakerOnicRoute(
        menu="exploration",
        orientation="SONIC",
        artifact_role="temporary_ts_seed_search_chart",
        purpose="initial_transition_state_seed_search",
    ),
    "minimum": KeymakerOnicRoute(
        menu="minimum",
        orientation="SONIC",
        artifact_role="seed_geometry",
        purpose="minimum_exploitation",
    ),
    "transition_state": KeymakerOnicRoute(
        menu="transition_state",
        orientation="SONIC",
        artifact_role="seed_geometry",
        purpose="transition_state_exploitation",
    ),
}


def keymaker_scientific_path_route(path: str) -> KeymakerOnicRoute:
    """Return one of the three explicit KEYMAKER scientific paths.

    Minimum and transition state are separate exploitation paths.  A caller
    cannot infer either one from the geometry; it must request the path.
    """

    normalized = str(path).strip().casefold().replace("-", "_")
    try:
        return _SCIENTIFIC_PATH_ROUTES[normalized]
    except KeyError as exc:
        raise ValueError(
            "KEYMAKER scientific path must be exploration, transition_state_search, "
            "minimum or transition_state"
        ) from exc


def normalize_keymaker_stationary_point(value: object) -> str:
    """Return the explicit KEYMAKER exploitation path or fail closed."""

    normalized = str(value).strip().casefold().replace("-", "_")
    if normalized not in KEYMAKER_EXPLOITATION_PATHS:
        raise ValueError(
            "KEYMAKER exploitation stationary point must be minimum or transition_state"
        )
    return normalized


def keymaker_onic_route(menu: str) -> KeymakerOnicRoute:
    """Return the single frozen ONIC route for a Keymaker scientific branch."""

    normalized = str(menu).strip().casefold()
    try:
        return _ROUTES[normalized]
    except KeyError as exc:
        raise ValueError(f"KEYMAKER menu {menu!r} has no ONIC branch route") from exc


def inspect_keymaker_onic_handoff(
    path: Path | str,
    *,
    menu: str,
) -> dict[str, object]:
    """Validate one frozen SMITH chart and return its opaque LINK handoff."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"KEYMAKER ONIC artifact does not exist: {source}")
    route = keymaker_onic_route(menu)
    from matrix_smith import (
        composite_onic_definition_identity_sha256,
        read_gic_definition_from_xyzin,
        read_onic_block_contract_from_xyzin,
        sonic_definition_identity_sha256,
    )

    composite = read_onic_block_contract_from_xyzin(source, required=False)
    if composite is not None:
        if composite.orientation != route.orientation:
            raise ValueError(
                f"KEYMAKER {route.menu} requires {route.orientation}, "
                f"but the typed SMITH contract is {composite.orientation}"
            )
        if composite.global_audit.status != "PASS":
            raise ValueError("KEYMAKER refuses a typed ONIC contract without a passing audit")
        contract_kind = "TYPED_BLOCK_DIRECT_SUM"
        contract_schema = composite.schema
        identity = composite_onic_definition_identity_sha256(composite)
        target_rank = composite.global_audit.target_rank
        block_identifiers = tuple(block.identifier for block in composite.blocks)
        validation = "SMITH_TYPED_GLOBAL_AUDIT_PASS"
        from matrix_smith import read_typed_onic_artifact_from_xyzin

        artifact = read_typed_onic_artifact_from_xyzin(source, required=False)
        if artifact is not None and artifact.definition != composite:
            raise ValueError("KEYMAKER typed-ONIC artifact contradicts its block contract")
        direct_launch_ready = artifact is not None
    else:
        from matrix_link import validate_link_onic_contract

        definition = read_gic_definition_from_xyzin(source)
        gate = validate_link_onic_contract(
            source,
            definition=definition,
            orientation=route.orientation,
        )
        contract_kind = "FROZEN_GIC_CHART"
        contract_schema = definition.contract_schema_version
        identity = sonic_definition_identity_sha256(definition)
        target_rank = definition.target_rank
        block_identifiers = ()
        validation = gate.status
        direct_launch_ready = True
    if validation != "PASS" and validation != "SMITH_TYPED_GLOBAL_AUDIT_PASS":
        raise ValueError(f"KEYMAKER ONIC handoff validation failed: {validation}")
    return {
        "schema": KEYMAKER_ONIC_HANDOFF_SCHEMA,
        "core": route.core,
        "taxonomy": list(KEYMAKER_ONIC_TAXONOMY),
        "menu": route.menu,
        "orientation": route.orientation,
        "purpose": route.purpose,
        "artifact_role": route.artifact_role,
        "owner": "SMITH",
        "consumer": "LINK",
        "source_path": str(source),
        "contract_kind": contract_kind,
        "contract_schema": contract_schema,
        "contract_identity_sha256": identity,
        "target_rank": int(target_rank),
        "block_identifiers": list(block_identifiers),
        "validation": validation,
        "direct_launch_ready": direct_launch_ready,
        "immutable": True,
        "keymaker_coordinate_interpretation": "FORBIDDEN",
        "route": asdict(route),
    }


__all__ = [
    "KEYMAKER_EXPLOITATION_PATHS",
    "KEYMAKER_ONIC_HANDOFF_SCHEMA",
    "KEYMAKER_ONIC_TAXONOMY",
    "KEYMAKER_SCIENTIFIC_PATHS",
    "KeymakerOnicRoute",
    "inspect_keymaker_onic_handoff",
    "keymaker_onic_route",
    "keymaker_scientific_path_route",
    "normalize_keymaker_stationary_point",
]
