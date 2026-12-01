#!/usr/bin/env python3
"""Install ORACLE into a fresh venv and run the publication smoke corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


EXPECTED = {
    "benzene": ("D6h", 12, 1, 6),
    "cubane": ("Oh", 20, 5, 0),
    "pyrene": ("D2h", 29, 4, 16),
    "ferrocene": ("D5h", 30, 2, 10),
    "quasi_symmetric_water": ("C2v", 2, 0, 0),
    "water_dimer": ("Cs", 4, 0, 0),
    "ethanol": ("C1", 8, 0, 0),
}

EXPECTED_ORACLE_WHEEL_MODULES = {
    "__init__.py",
    "__main__.py",
    "_version.py",
    "api.py",
    "atom_classes.py",
    "atom_typing.py",
    "batch.py",
    "cache.py",
    "capture_electronic_sites.py",
    "cli.py",
    "config.py",
    "coordination_input.py",
    "dependencies.py",
    "electronic_population.py",
    "electrostatics.py",
    "facade.py",
    "gui.py",
    "hbond_charge_response.py",
    "hbond_training.py",
    "initial_structure.py",
    "integrity.py",
    "layers.py",
    "lcb26.py",
    "lcb26_mapping.py",
    "amino_acid_libraries.py",
    "lcb26_exploitation.py",
    "perception_proposal.py",
    "tank.py",
    "migrations.py",
    "minimal.py",
    "peptides.py",
    "qm_versions.py",
    "refinement.py",
    "structure_refinement.py",
    "reaction_contacts.py",
    "remote.py",
    "remote_versions.py",
    "rings.py",
    "scope.py",
    "synthon_fingerprint.py",
    "validation.py",
    "auxiliary_contacts.py",
    "contact_graph.py",
    "coordinate_atlas.py",
    "force_field_topology.py",
    "gfn2_symmetry.py",
    "initial_geometry_quality.py",
    "initial_hessian.py",
    "keymaker_handoff.py",
    "link_fragments.py",
    "local_anc.py",
    "local_perception.py",
    "link.py",
    "multicenter_domains.py",
    "optimization_chart.py",
    "orbital_regions.py",
    "perception_history.py",
    "perception_policy.py",
    "perception_reporting.py",
    "perception_robustness.py",
    "perception_workflow.py",
    "preoptimization_topology.py",
    "primitive_classes.py",
    "robustness_dataset.py",
    "selective_out_of_plane.py",
    "selective_topology.py",
    "sonic_contract_builder.py",
    "special_primitives.py",
    "topology_domains.py",
    "transition_state_geometry.py",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Directory made by build_oracle_release.py")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter used to create the venv")
    args = parser.parse_args()
    release = args.release.expanduser().resolve()
    wheelhouse = release / "wheels"
    if not wheelhouse.is_dir():
        raise SystemExit(f"missing ORACLE wheelhouse: {wheelhouse}")
    _verify_release_manifest(release)
    _verify_oracle_wheel_surface(wheelhouse)

    with tempfile.TemporaryDirectory(prefix="oracle-clean-install-") as scratch_text:
        scratch = Path(scratch_text)
        environment = scratch / "venv"
        subprocess.run([args.python, "-m", "venv", str(environment)], check=True)
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        executable = environment / ("Scripts/oracle.exe" if sys.platform == "win32" else "bin/oracle")
        subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        subprocess.run(
            [str(python), "-m", "pip", "install", "--find-links", str(wheelhouse), "matrix-oracle"],
            check=True,
        )
        subprocess.run([str(executable), "doctor"], check=True, cwd=scratch)
        examples = scratch / "examples"
        subprocess.run([str(executable), "examples", str(examples)], check=True, cwd=scratch)

        reports: dict[str, dict[str, object]] = {}
        for name, expected in EXPECTED.items():
            output = scratch / f"{name}.xyzin"
            report = scratch / f"{name}.json"
            subprocess.run(
                [
                    str(executable),
                    "analyze",
                    str(examples / f"{name}.xyz"),
                    "-o",
                    str(output),
                    "--report",
                    str(report),
                    "--cartesian-symmetrization",
                    "apply",
                ],
                check=True,
                cwd=scratch,
            )
            payload = json.loads(report.read_text(encoding="utf-8"))
            observed = (
                payload["geometry"]["point_group"],
                payload["topology"]["bond_count"],
                payload["topology"]["ring_count"],
                len(payload["topology"]["aromatic_atoms"]),
            )
            if observed != expected:
                raise RuntimeError(f"{name}: expected {expected}, observed {observed}")
            class_count = len(payload["synthon_atom_classes"]["classes"])
            if name == "ethanol" and class_count != 5:
                raise RuntimeError(
                    f"ethanol: expected 5 synthon atom classes, observed {class_count}"
                )
            reports[name] = {
                "expected": expected,
                "observed": observed,
                "synthon_atom_class_count": class_count,
                "status": "PASS",
            }

        summary = {
            "schema": "matrix.oracle.clean_install.v1",
            "python": subprocess.check_output([str(python), "--version"], text=True).strip(),
            "cases": reports,
            "standalone_entrypoint": executable.is_file(),
            "status": "PASS",
        }
        summary_path = release / "oracle-clean-install.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(summary_path)
    return 0


def _verify_release_manifest(release: Path) -> None:
    manifest_path = release / "oracle-release-manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in payload["artifacts"]:
        path = release / record["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise RuntimeError(f"release checksum mismatch: {path}")


def _verify_oracle_wheel_surface(wheelhouse: Path) -> None:
    wheels = sorted(wheelhouse.glob("matrix_oracle-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(
            f"expected one matrix-oracle wheel, found {len(wheels)} in {wheelhouse}"
        )
    with zipfile.ZipFile(wheels[0]) as archive:
        observed = {
            Path(name).name
            for name in archive.namelist()
            if name.startswith("matrix_oracle/")
            and name.count("/") == 1
            and name.endswith(".py")
        }
    if observed != EXPECTED_ORACLE_WHEEL_MODULES:
        missing = sorted(EXPECTED_ORACLE_WHEEL_MODULES - observed)
        unexpected = sorted(observed - EXPECTED_ORACLE_WHEEL_MODULES)
        raise RuntimeError(
            "standalone ORACLE wheel surface mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
