from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from matrix_morpheus import resolve_xyzin_deltabvib
from matrix_trinity import (
    CurvilinearDeltaBVibJob,
    NonredundantInternalCubicField,
    TrinityDeltaBVibService,
)


XYZIN = """3
water cache test
O 0 0 0
H 0.9572 0 0
H -0.239987 0.926627 0

#ISOTOPOLOGUES
SCHEMA oracle.xyz.isotopologues.v1
UNITS ROTATIONAL=MHz DELTAVIB=MHz DELTAEL=MHz SIGMA=MHz
INDEXING ATOMS=ONE_BASED
BEGIN parent
DEFINITION parent
ROTATIONAL_MHZ A=822180.1 B=437776.6 C=285669.5
END
BEGIN D1
DEFINITION 2:2
ROTATIONAL_MHZ A=694359.9 B=273873.3 C=196405.8
END
"""


@dataclass
class _CountingProvider:
    calls: list[str]

    def calculate(self, label, substitutions):
        self.calls.append(label)
        return type(
            "Correction",
            (),
            {
                "label": label,
                "substitutions": dict(substitutions),
                "delta_MHz": (1.0, 2.0, 3.0),
                "source": f"TRINITY fixture {sorted(substitutions.items())}",
            },
        )()


def test_morpheus_calls_trinity_only_for_missing_xyzin_rows(tmp_path):
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(XYZIN, encoding="utf-8")
    provider = _CountingProvider([])

    first = resolve_xyzin_deltabvib(xyzin, provider)
    assert first.trinity_invoked
    assert first.calculated_labels == ("parent", "D1")
    assert provider.calls == ["parent", "D1"]
    assert all(row.correction.as_tuple() == (1.0, 2.0, 3.0) for row in first.observations)

    second = resolve_xyzin_deltabvib(xyzin, provider)
    assert not second.trinity_invoked
    assert second.cached_labels == ("parent", "D1")
    assert provider.calls == ["parent", "D1"]


def test_missing_deltavib_requires_trinity_service(tmp_path):
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(XYZIN, encoding="utf-8")
    with pytest.raises(ValueError, match="supply a TRINITY"):
        resolve_xyzin_deltabvib(xyzin)


def test_computed_route_replaces_cached_rows_and_checks_isotope_identity(tmp_path):
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(XYZIN, encoding="utf-8")
    provider = _CountingProvider([])
    resolve_xyzin_deltabvib(xyzin, provider)
    provider.calls.clear()
    recalculated = resolve_xyzin_deltabvib(
        xyzin, provider, recalculate_all=True
    )
    assert recalculated.cached_labels == ()
    assert recalculated.calculated_labels == ("parent", "D1")
    assert provider.calls == ["parent", "D1"]

    class WrongIsotope:
        def calculate(self, label, substitutions):
            return type("Correction", (), {
                "label": label,
                "substitutions": {},
                "delta_MHz": (1.0, 2.0, 3.0),
                "source": "wrong isotope",
            })()

    with pytest.raises(ValueError, match="isotope identity"):
        resolve_xyzin_deltabvib(xyzin, WrongIsotope(), recalculate_all=True)


def test_trinity_internal_field_service_returns_auditable_isotope_correction():
    geometry = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.926627, 0.0))
    )
    b_matrix = np.asarray(
        (
            (-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.2507, -0.9681, 0.0, 0.0, 0.0, 0.0, -0.2507, 0.9681, 0.0),
            (0.72, 0.91, 0.0, 0.0, -1.05, 0.0, -0.72, 0.14, 0.0),
        )
    )
    harmonic = np.asarray(
        ((0.55, 0.025, -0.018), (0.025, 0.58, -0.022), (-0.018, -0.022, 0.20))
    )
    cubic = np.zeros((3, 3, 3))
    cubic[0, 0, 0], cubic[1, 1, 1], cubic[2, 2, 2] = -0.12, -0.10, 0.035
    field = NonredundantInternalCubicField(harmonic, cubic, 1.0, 3)
    service = TrinityDeltaBVibService(
        (
            CurvilinearDeltaBVibJob(
                field,
                b_matrix,
                np.zeros((3, 9, 9)),
                ("O", "H", "H"),
                geometry,
                acquisition="gradient",
                normal_mode_basis="sonic",
            ),
        )
    )

    result = service.calculate("D1", {2: 2})
    assert len(result.delta_MHz) == 3
    assert np.all(np.isfinite(result.delta_MHz))
    assert result.acquisition == "gradient"
    assert result.normal_mode_basis == "sonic"
    assert "acquisition=gradient" in result.source
