import numpy as np
import pytest

from matrix_architect.xtb_hessian_corpus import _feature_value
from matrix_architect.xtb_hessian_scaling import _oracle_perceived_bond_orders, xtb_primitive_features


def test_so_modifier_selects_terminal_oxygen_not_soh_or_cs():
    atoms = ("S", "O", "O", "H", "C")
    manifest = {"coordinates": {"R": [[1, 2], [1, 3], [3, 4], [1, 5]],
                                "A": [[2, 1, 3]], "D": [[2, 1, 3, 4]]}}
    features = xtb_primitive_features(manifest, atoms, atoms, np.zeros(5), np.ones((5, 5)))
    assert [_feature_value(f, "bond_type:SO") for f in features] == [1, 0, 0, 0, 0, 0]


def test_so_modifier_accepts_reversed_atom_order_and_not_missing_metadata():
    atoms = ("O", "S")
    features = xtb_primitive_features({"coordinates": {"R": [[1, 2]]}},
                                     atoms, atoms, np.zeros(2), np.ones((2, 2)))
    assert _feature_value(features[0], "bond_type:SO") == 1
    assert _feature_value({"family": "R", "elements": ["S", "O"]}, "bond_type:SO") == 0


def test_so_bond_order_modifier_is_continuous_and_local():
    feature = {"family": "R", "terminal_sulfur_oxygen_stretch": True,
               "geometric_mean_mayer_order": 1.6}
    assert _feature_value(feature, "bond_order:SO") == pytest.approx(np.log(1.6))
    feature["geometric_mean_mayer_order"] = 1.7
    assert _feature_value(feature, "bond_order:SO") == pytest.approx(np.log(1.7))
    feature["terminal_sulfur_oxygen_stretch"] = False
    assert _feature_value(feature, "bond_order:SO") == 0


@pytest.mark.parametrize("order, expected", [(1.941, 0), (2., 0), (2.345, 1)])
def test_so_threshold_uses_perception_not_mayer(order, expected):
    atoms = ("O", "S")
    topology = {"entries": [{"bond_order_components": [
        {"atoms": [2, 1], "bond_order": order}]}]}
    features = xtb_primitive_features({"coordinates": {"R": [[1, 2]]}},
        atoms, atoms, np.zeros(2), np.ones((2, 2)) * 1.645,
        perceived_bond_orders=_oracle_perceived_bond_orders(topology))
    assert _feature_value(features[0], "bond_type:SO_gt2") == expected


def test_so_threshold_rejects_missing_perception_order():
    feature = {"family": "R", "terminal_sulfur_oxygen_stretch": True,
               "geometric_mean_mayer_order": 2.5}
    with pytest.raises(ValueError, match="ORACLE perception"):
        _feature_value(feature, "bond_type:SO_gt2")
