"""Molecular integration audit (not just isolated primitive evaluations)."""
from pathlib import Path
import numpy as np
import pytest
from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_fragments import write_fragment_build_section
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_smith import build_gic_definition_from_oracle_contract
from matrix_smith.oracle_contract_consumer import load_validated_oracle_candidate_pool
from matrix_smith.evaluation import evaluate_gic_values_and_sparse_b_matrix

EXAMPLES = Path(__file__).resolve().parents[1] / "packages/matrix-oracle/src/matrix_oracle/data/examples"


@pytest.mark.parametrize("name", ["ethanol", "benzene", "cubane", "pyrene",
                                  "saccharin", "ferrocene", "water_dimer"])
def test_molecular_handoff(name, tmp_path, monkeypatch):
    target = tmp_path / f"{name}.xyzin"
    preprocess_to_enriched_xyz(EXAMPLES / f"{name}.xyz", target)
    write_fragment_build_section(target)
    write_validation_section(target)
    contract = write_oracle_sonic_contract_from_xyzin(target)
    pool = load_validated_oracle_candidate_pool(target)
    import matrix_smith.runtime.gicforge_python as runtime
    def forbidden_perception(*args, **kwargs):
        raise AssertionError("SMITH must consume the frozen ORACLE topology")
    monkeypatch.setattr(runtime, "build_topology_objects", forbidden_perception)
    definition = build_gic_definition_from_oracle_contract(target, symmetrize=True)
    assert any("UNBOUND_TERMS=0" in line for line in definition.semantic_diagnostics)
    assert definition.rank == definition.target_rank
    xyz = np.asarray(pool.coordinates_angstrom)
    values, b = evaluate_gic_values_and_sparse_b_matrix(definition, coordinates_angstrom=xyz)
    assert np.isfinite(values).all()
    rows = np.asarray([row.to_dense() for row in b.rows])
    assert np.isfinite(rows).all()
    # Directional chain-rule check through the final SONIC combinations.
    direction = np.random.default_rng(42).normal(size=xyz.shape)
    epsilon = 1.e-6
    plus, _ = evaluate_gic_values_and_sparse_b_matrix(definition, coordinates_angstrom=xyz+epsilon*direction)
    minus, _ = evaluate_gic_values_and_sparse_b_matrix(definition, coordinates_angstrom=xyz-epsilon*direction)
    np.testing.assert_allclose((plus-minus)/(2*epsilon), rows @ direction.ravel(), atol=2.e-6, rtol=2.e-5)
    print(name, "ORACLE", sorted({p.family for p in contract.primitive_candidates}),
          "SONIC", sorted({g.family for g in definition.gics}))
    # The binding must reject an incomplete source pool, not regenerate it.
    from dataclasses import replace
    from matrix_smith.primitive_handoff import bind_oracle_measurements
    from matrix_smith.contracts import GICForgeContractError
    with pytest.raises(GICForgeContractError, match="missing ORACLE measurements"):
        bind_oracle_measurements(definition, replace(pool, candidates=()))


@pytest.mark.parametrize("name,family", [("cubane", "FACE_FLAP"), ("cubane", "FACE_HINGE"),
    ("ferrocene", "CENTER_FACE_DIST"), ("ferrocene", "FACE_DIRECTION_ANGLE"),
    ("water_dimer", "CONTACT_CENTER_ANGLE")])
def test_new_family_in_complete_numerical_chart(name, family, tmp_path):
    """Require a new family in a full-rank chart, not an unused candidate."""
    from dataclasses import replace
    from ase.io import read, write
    from matrix_fragments import write_interaction_center_section
    from matrix_smith.models import FrozenGIC
    from matrix_smith.oracle_contract_consumer import select_frozen_oracle_candidates
    from matrix_smith.primitive_handoff import bind_oracle_measurements
    from matrix_smith.definition import gic_definition_section_lines, read_gic_definition_from_xyzin
    from matrix_core import replace_section

    source, target = tmp_path / "probe.xyz", tmp_path / "probe.xyzin"
    atoms = read(EXAMPLES / f"{name}.xyz")
    atoms.positions += .03 * np.random.default_rng(51).normal(size=atoms.positions.shape)
    write(source, atoms)
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_interaction_center_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    pool = load_validated_oracle_candidate_pool(target)
    chosen = select_frozen_oracle_candidates(target, target_rank=1, family_quotas={family: 1},
                                             allow_closing_contacts=True).selected[0]
    definition = build_gic_definition_from_oracle_contract(target)
    chosen = replace(chosen, identifier="P_AUDIT", name="P_AUDIT")
    trial = replace(definition, primitives=definition.primitives + (chosen,),
        gics=(FrozenGIC("G_AUDIT", "G_AUDIT", family, "A", chosen.identifier,
                       "NONE", ((chosen.identifier, 1.),)),) + definition.gics)
    xyz = np.asarray(pool.coordinates_angstrom)
    _, matrix = evaluate_gic_values_and_sparse_b_matrix(trial, coordinates_angstrom=xyz)
    rows = np.asarray([r.to_dense() for r in matrix.rows])
    # Exchange one scalar coordinate; never split indivisible linear-bend pairs.
    primitive_by_id = {p.identifier: p for p in trial.primitives}
    selected_indices = None
    for removed, gic in enumerate(trial.gics[1:], 1):
        terms = gic.coefficients or ((gic.primitive_id, 1.),)
        if any(primitive_by_id[p].function == "L" for p, c in terms if c):
            continue
        indices = tuple(i for i in range(len(rows)) if i != removed)
        if np.linalg.matrix_rank(rows[list(indices)], tol=1.e-8) == definition.rank:
            selected_indices = indices
            break
    assert selected_indices is not None
    final = replace(trial, gics=tuple(trial.gics[i] for i in selected_indices))
    final = bind_oracle_measurements(final, pool)
    replace_section(target, "GIC", gic_definition_section_lines(final))
    final = read_gic_definition_from_xyzin(target)
    assert any(g.family == family for g in final.gics)
    values, matrix = evaluate_gic_values_and_sparse_b_matrix(final, coordinates_angstrom=xyz)
    rows = np.asarray([r.to_dense() for r in matrix.rows])
    assert np.linalg.matrix_rank(rows, tol=1.e-8) == definition.rank
    delta = np.random.default_rng(27).normal(size=xyz.shape)
    plus, _ = evaluate_gic_values_and_sparse_b_matrix(final, coordinates_angstrom=xyz+1.e-6*delta)
    minus, _ = evaluate_gic_values_and_sparse_b_matrix(final, coordinates_angstrom=xyz-1.e-6*delta)
    np.testing.assert_allclose((plus-minus)/2.e-6, rows @ delta.ravel(), atol=3.e-6, rtol=2.e-5)
