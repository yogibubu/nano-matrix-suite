"""Runtime contracts shared by KEYMAKER and scientific backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


FROZEN_KEYMAKER_STAGES = (
    "SENTINEL-basin-definition",
    "ZAFF-fast-GA",
    "CYPHER-reduction-and-medoid-selection",
    "exact-equivalent-geometry-deduplication",
    "xTB-medoid-optimization",
    "ORACLE-GDV32-L0-single-point",
    "ORACLE-GDV32-L0-optimization-and-Hessian",
)

ZAFF_PROMOTION_CERTIFICATION_SCHEMA = (
    "matrix.architect.zaff_promotion_certification.v1"
)
ZAFF_LEVELS = ("ZAFF0", "ZAFF1", "ZAFF2", "ZAFF3", "ZAFF4")


def validate_zaff_promotion_chain(
    requested_level: str,
    certifications: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Fail closed unless every adjacent ZAFF promotion is certified.

    This gate is additive and leaves the frozen KEYMAKER stage sequence intact.
    """

    requested = str(requested_level).strip().upper()
    aliases = {"FAST": "ZAFF0", "ZAFF-FAST": "ZAFF0", "FULL": "ZAFF4", "ZAFF-FULL": "ZAFF4"}
    requested = aliases.get(requested, requested)
    if requested not in ZAFF_LEVELS:
        raise ValueError(f"unknown ZAFF level: {requested_level}")
    required = ZAFF_LEVELS[1 : ZAFF_LEVELS.index(requested) + 1]
    accepted: dict[str, Mapping[str, Any]] = {}
    for certificate in certifications:
        if certificate.get("schema") != ZAFF_PROMOTION_CERTIFICATION_SCHEMA:
            continue
        target = str(certificate.get("target_level", "")).upper()
        source = str(certificate.get("source_level", "")).upper()
        if target not in ZAFF_LEVELS[1:]:
            continue
        expected_source = ZAFF_LEVELS[ZAFF_LEVELS.index(target) - 1]
        complete = (
            isinstance(certificate.get("diagnostics"), Mapping)
            and isinstance(certificate.get("thresholds"), Mapping)
            and isinstance(certificate.get("failures"), Sequence)
            and not isinstance(certificate.get("failures"), (str, bytes))
            and len(certificate.get("failures", ())) == 0
        )
        if source == expected_source and certificate.get("passed") is True and complete:
            accepted[target] = certificate
    missing = [target for target in required if target not in accepted]
    if missing:
        raise ValueError(
            f"{requested} requires passed adjacent promotion certificates for {missing}"
        )
    return tuple(accepted[target] for target in required)


def validate_frozen_keymaker_stage_sequence(
    completed_stages: Sequence[str], *, allow_prefix: bool = True
) -> tuple[str, ...]:
    """Validate the ordered, non-skippable exploration/exploitation stages."""

    observed = tuple(str(stage).strip() for stage in completed_stages)
    if any(not stage for stage in observed):
        raise ValueError("KEYMAKER protocol stages must be non-empty")
    expected = FROZEN_KEYMAKER_STAGES
    if allow_prefix and observed == expected[: len(observed)]:
        return observed
    if observed == expected:
        return observed
    raise ValueError(
        "invalid frozen KEYMAKER stage sequence: "
        f"expected prefix of {expected!r}, received {observed!r}"
    )


def frozen_keymaker_stage_labels() -> dict[str, dict[str, str]]:
    """Stable bilingual labels for GUI/report consumers."""

    return {
        "SENTINEL-basin-definition": {"it": "Definizione bacini SENTINEL", "en": "SENTINEL basin definition"},
        "ZAFF-fast-GA": {"it": "Esplorazione GA ZAFF-fast", "en": "ZAFF-fast GA exploration"},
        "CYPHER-reduction-and-medoid-selection": {"it": "Riduzione e medoidi CYPHER", "en": "CYPHER reduction and medoid selection"},
        "exact-equivalent-geometry-deduplication": {"it": "Deduplicazione geometrica esatta", "en": "Exact-equivalent geometry deduplication"},
        "xTB-medoid-optimization": {"it": "Ottimizzazione xTB dei medoidi", "en": "xTB medoid optimization"},
        "ORACLE-GDV32-L0-single-point": {"it": "Single point L0 ORACLE/GDV32", "en": "ORACLE/GDV32 L0 single point"},
        "ORACLE-GDV32-L0-optimization-and-Hessian": {"it": "Ottimizzazione e Hessiano L0 ORACLE/GDV32", "en": "ORACLE/GDV32 L0 optimization and Hessian"},
    }
