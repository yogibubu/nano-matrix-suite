from __future__ import annotations

import json

import pytest

from matrix_core import ScientificStateManifest, canonical_sha256
from matrix_oracle.cache import read_cached, write_cached
from matrix_smith.cache import load_json, store_json


def _manifest(parameter: int = 1) -> ScientificStateManifest:
    return ScientificStateManifest(
        stage="oracle-to-smith",
        inputs={"geometry": canonical_sha256({"xyz": "water"})},
        contracts={"sonic": canonical_sha256({"definition": "frozen"})},
        parameters={"parameter": parameter},
    )


def test_scientific_state_is_canonical_and_tamper_evident() -> None:
    first = _manifest()
    restored = ScientificStateManifest.from_dict(first.to_dict())
    assert restored.state_sha256 == first.state_sha256
    assert _manifest(2).state_sha256 != first.state_sha256

    tampered = first.to_dict()
    tampered["parameters"]["parameter"] = 9
    with pytest.raises(ValueError, match="digest"):
        ScientificStateManifest.from_dict(tampered)


@pytest.mark.parametrize(
    ("writer", "reader"),
    ((write_cached, read_cached), (store_json, load_json)),
)
def test_oracle_and_smith_reject_cache_from_a_different_scientific_state(
    tmp_path,
    writer,
    reader,
) -> None:
    current = _manifest()
    stale = _manifest(2)
    writer(
        tmp_path,
        "a" * 64,
        {"value": 1},
        state_sha256=current.state_sha256,
    )

    assert reader(
        tmp_path,
        "a" * 64,
        expected_state_sha256=current.state_sha256,
    ) == {"value": 1}
    assert (
        reader(
            tmp_path,
            "a" * 64,
            expected_state_sha256=stale.state_sha256,
        )
        is None
    )

    stored = json.loads(
        next(tmp_path.rglob("a" * 64 + ".json")).read_text(encoding="utf-8")
    )
    assert stored["state_sha256"] == current.state_sha256
