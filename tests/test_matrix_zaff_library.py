from __future__ import annotations

import hashlib
import json

import numpy as np

from matrix_architect import (
    ZaffForceField,
    add_monomer_reference_to_library,
    create_zaff_library,
    default_zaff_library_path as architect_default_zaff_library_path,
    resolve_zaff_monomer as architect_resolve_zaff_monomer,
    save_force_field,
    promote_monomer_reference_in_library,
)
from matrix_zaff import (
    ZAFF_LIBRARY_SCHEMA,
    ZAFF_MONOMER_REFERENCE_SCHEMA,
    default_zaff_library_path,
    list_zaff_monomers,
    resolve_zaff_force_field,
    resolve_zaff_monomer,
    zaff_molecule_fingerprint,
)


def test_bundled_monomer_library_exposes_intrinsic_zaff_state():
    assert architect_default_zaff_library_path() == default_zaff_library_path()
    records = list_zaff_monomers()
    assert len(records) >= 9
    water = resolve_zaff_monomer("H2O")
    assert water["id"] == "water"
    assert len(water["intrinsic_cm5_charges_e"]) == 3
    assert len(water["mayer_bond_orders"]) == 3
    assert len(water["atomic_synthons"]) == 3
    assert architect_resolve_zaff_monomer("H2O") == water
    assert water["electronic_observables"]["level"] == "PBE0/def2-TZVP"
    assert "APOC" in water["electronic_observables"]["backend"]
    assert water["reference_status"] == "DEFINITIVE"
    assert resolve_zaff_monomer("H2O", require_definitive=True) == water


def test_architect_adds_a_valid_monomer_reference_to_shared_manifest(tmp_path):
    manifest = create_zaff_library(tmp_path / "library")
    record = {
        "schema": ZAFF_MONOMER_REFERENCE_SCHEMA,
        "reference_status": "DEFINITIVE",
        "id": "h2",
        "aliases": ["hydrogen"],
        "atoms": ["H", "H"],
        "coordinates_angstrom": [[-0.37, 0.0, 0.0], [0.37, 0.0, 0.0]],
        "charge": 0,
        "multiplicity": 1,
        "intrinsic_cm5_charges_e": [0.0, 0.0],
        "mayer_bond_orders": [[1, 2, 1.0]],
        "atomic_synthons": [{"atom": 1}, {"atom": 2}],
    }
    add_monomer_reference_to_library(manifest, record)
    assert resolve_zaff_monomer("hydrogen", library=manifest)["id"] == "h2"
    assert resolve_zaff_monomer(
        "hydrogen", library=manifest, require_definitive=True
    )["reference_status"] == "DEFINITIVE"


def test_architect_promotes_only_transitional_monomer_record(tmp_path):
    manifest = create_zaff_library(tmp_path / "library")
    base = {
        "schema": ZAFF_MONOMER_REFERENCE_SCHEMA,
        "id": "h2",
        "atoms": ["H", "H"],
        "coordinates_angstrom": [[-0.37, 0.0, 0.0], [0.37, 0.0, 0.0]],
        "charge": 0,
        "multiplicity": 1,
        "intrinsic_cm5_charges_e": [0.0, 0.0],
        "mayer_bond_orders": [[1, 2, 1.0]],
        "atomic_synthons": [{"atom": 1}, {"atom": 2}],
    }
    add_monomer_reference_to_library(manifest, base)
    definitive = dict(base, reference_status="DEFINITIVE")
    promoted = promote_monomer_reference_in_library(manifest, definitive)
    assert promoted["reference_status"] == "DEFINITIVE"
    assert promoted["provenance"]["supersedes_reference_status"] == (
        "TRANSITIONAL_NOT_FOR_PRODUCTION_GA"
    )
    with np.testing.assert_raises_regex(ValueError, "cannot be overwritten"):
        promote_monomer_reference_in_library(manifest, definitive)


def test_runtime_library_only_selects_existing_artifacts(tmp_path):
    atoms = ("H", "H")
    coordinates = np.asarray(((-0.37, 0.0, 0.0), (0.37, 0.0, 0.0)))
    fields = tmp_path / "fields"
    fields.mkdir()
    field_path = save_force_field(
        fields / "h2.zaff.json",
        ZaffForceField(
            atoms=atoms,
            reference_coordinates_angstrom=coordinates,
            hessian_hartree_per_bohr2=np.eye(6),
        ),
    )
    digest = hashlib.sha256(field_path.read_bytes()).hexdigest()
    fingerprint = zaff_molecule_fingerprint(atoms, coordinates)
    manifest = tmp_path / "zaff_library.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": ZAFF_LIBRARY_SCHEMA,
                "entries": [
                    {
                        "id": "h2",
                        "path": "fields/h2.zaff.json",
                        "sha256": digest,
                        "force_field_schema": "matrix.zaff.force_field.v1",
                        "atoms": list(atoms),
                        "charge": 0,
                        "multiplicity": 1,
                        "molecule_fingerprint": fingerprint,
                        "priority": 1,
                    }
                ],
            }
        )
    )
    result = resolve_zaff_force_field(atoms, coordinates, library=manifest)
    assert result.selection == "ZAFF_LIBRARY_MATCH"
    assert result.realized_backend == "zaff"
    assert result.force_field_path == field_path.resolve()


def test_runtime_library_falls_back_without_creating_files(tmp_path):
    manifest = tmp_path / "zaff_library.json"
    manifest.write_text(json.dumps({"schema": ZAFF_LIBRARY_SCHEMA, "entries": []}))
    before = tuple(tmp_path.iterdir())
    result = resolve_zaff_force_field(
        ("He",),
        np.zeros((1, 3)),
        library=manifest,
    )
    after = tuple(tmp_path.iterdir())
    assert result.selection == "GFN_FF_FALLBACK"
    assert result.realized_backend == "gfn-ff"
    assert result.force_field_path is None
    assert before == after



def test_cache_compiled_field_changes_when_local_parameters_change(tmp_path,monkeypatch):
    import copy
    import matrix_architect.seed_compiler as compiler
    from matrix_architect.library import create_zaff_library,resolve_or_compile_zaff_force_field
    from matrix_architect.model import load_force_field
    payload=copy.deepcopy(compiler._load_zaff0_local_refit())
    monkeypatch.setattr(compiler,'_load_zaff0_local_refit',lambda:payload)
    monkeypatch.setenv('MATRIX_ZAFF_CACHE',str(tmp_path/'cache'))
    library=create_zaff_library(tmp_path/'library')
    atoms=('O','H','H');xyz=np.array([[0.,0.,0.],[.97,0.,0.],[-.25,.94,0.]])
    first=resolve_or_compile_zaff_force_field(atoms,xyz,library=library)
    assert first.force_field_path is not None
    before=first.force_field_path.read_bytes()
    payload['angle_curvature_scale']=float(payload.get('angle_curvature_scale',1.))*1.01
    second=resolve_or_compile_zaff_force_field(atoms,xyz,library=library)
    assert second.force_field_path is not None
    assert first.force_field_path!=second.force_field_path
    assert first.force_field_path.read_bytes()==before
    a=load_force_field(first.force_field_path);b=load_force_field(second.force_field_path)
    assert not np.allclose(a.hessian_hartree_per_bohr2,b.hessian_hartree_per_bohr2)
    same=resolve_or_compile_zaff_force_field(atoms,xyz,library=library)
    assert same.force_field_path==second.force_field_path
