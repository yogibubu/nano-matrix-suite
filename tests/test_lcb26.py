from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_lcb26_manifest_and_geometries_are_valid():
    completed = subprocess.run(
        [sys.executable, "tools/audit/validate_lcb26.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert '"id": "saccharin"' in completed.stdout
    assert '"id": "d-xylose-aconf00"' in completed.stdout
    assert '"id": "d-xylose-aconf10"' in completed.stdout
    assert '"id": "erythrose-alpha-e2-scp-acp-a"' in completed.stdout
    assert '"id": "erythrose-beta-1e-a-scp-scp"' in completed.stdout
    assert '"id": "erythrulose-as-scp-s-scp-scp"' in completed.stdout
    assert '"id": "threose-alpha-e2-a-scp-scp"' in completed.stdout
    assert '"id": "threose-alpha-e2-a-scm-scp"' in completed.stdout
    assert '"id": "threose-beta-1e-a-scm-a"' in completed.stdout
    assert '"id": "fructose-conf34"' in completed.stdout
    assert '"id": "fructose-conf79"' in completed.stdout
    assert '"id": "glycidaldehyde-t"' in completed.stdout
    assert '"id": "glycidol-gm-c-inner"' in completed.stdout
    assert '"id": "glycidol-gp-t-outer"' in completed.stdout
    assert '"id": "glycolic-acid"' in completed.stdout
    assert '"id": "glycolaldehyde"' in completed.stdout
    assert '"id": "glyceraldehyde-c-gm"' in completed.stdout
    assert '"id": "glyceraldehyde-c-gp-1"' in completed.stdout
    assert '"id": "glyceraldehyde-c-gp-2"' in completed.stdout
    assert '"id": "glycerol-a1"' in completed.stdout
    assert '"id": "glycerol-b2"' in completed.stdout
    assert '"id": "glycerol-b3"' in completed.stdout
    assert '"id": "glycerol-c5"' in completed.stdout
    assert '"id": "glycerol-b7"' in completed.stdout
    assert '"id": "1,3-dihydroxyacetone-c-c"' in completed.stdout
    assert completed.stdout.count('"formula": "C5H10O5"') == 2
    assert completed.stdout.count('"formula": "C4H8O4"') == 6
    assert completed.stdout.count('"formula": "C6H12O6"') == 2
    assert completed.stdout.count('"formula": "C3H4O2"') == 1
    assert completed.stdout.count('"formula": "C3H6O2"') == 2
    assert completed.stdout.count('"formula": "C2H4O3"') == 1
    assert completed.stdout.count('"formula": "C2H4O2"') == 1
    assert completed.stdout.count('"formula": "C3H6O3"') == 4
    assert completed.stdout.count('"formula": "C3H8O3"') == 5
    assert '"level": "PL2"' in completed.stdout


def test_alpha_d_glucopyranose_overlap_example_passes_quality_and_oracle():
    example = ROOT / "data" / "lcb26" / "examples" / "alpha-d-glucopyranose"
    assembly = json.loads((example / "assembly.json").read_text(encoding="utf-8"))
    oracle = json.loads((example / "oracle-report.json").read_text(encoding="utf-8"))

    assert assembly["target_heavy_atoms"] == 12
    assert assembly["covered_heavy_atoms"] == 12
    assert assembly["quality"] == {"status": "PASS", "warnings": []}
    assert len(assembly["steps"]) == 2
    assert len(assembly["steps"][1]["overlap_atoms"]) == 4
    assert assembly["pose_optimization"]["max_overlap_rmsd_angstrom"] < 0.35
    assert assembly["steps"][0]["source"].endswith("d-xylose-aconf10.xyz")
    assert assembly["steps"][1]["source"].endswith("glycerol-c5.xyz")

    assert oracle["validation"]["status"] == "PASS"
    assert oracle["geometry"]["atom_count"] == 24
    assert oracle["topology"]["ring_count"] == 1
    assert oracle["topology"]["rings"][0]["size"] == 6


def test_dihydroxyacetone_leave_one_identity_out_is_reproducible(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "tools/audit/validate_lcb26_leave_one_out.py",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)

    assert report["protocol"] == "leave-one-chemical-identity-out"
    assert report["target"]["excluded_same_identity_records"] == [
        "1,3-dihydroxyacetone-c-c"
    ]
    assert report["target"]["reference_used_only_for_post_reconstruction_scoring"]
    reconstruction = report["reconstruction"]
    assert reconstruction["selected_sources"] == [
        "data/lcb26/geometries/PL2/glyceraldehyde-c-gp-2.xyz",
        "data/lcb26/geometries/PCS2/pyruvic_acid.xyz",
    ]
    assert reconstruction["quality_warnings"] == []
    assert reconstruction["conformer_assignment_pass"]
    assert reconstruction["heavy_atom_rmsd_angstrom"] < 0.08
    # The graph-cover reconstruction uses the highest-ranked different
    # chemical identity plus a carbonyl completion fragment.  It preserves the
    # withheld conformer and sub-0.08 A heavy scaffold without fitting to the
    # reference; the all-atom diagnostic remains reproducible to 0.15 A.
    assert reconstruction["all_atom_rmsd_angstrom"] < 0.15
    assert all(
        torsion["cis_assignment"]
        for torsion in reconstruction["hydroxyl_torsions"]
    )
