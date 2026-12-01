#!/usr/bin/env python3
"""Fit the complete Saito HO2 microwave subset distributed by JPL."""

from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from matrix_rovib import (  # noqa: E402
    ElectronSpin,
    NativeRotorParameters,
    NuclearSpin,
    SpinHyperfineModel,
    fit_assigned_spectrum,
)


DEFAULT_LINES = ROOT / "tests/fixtures/lock/ho2_saito_1977_jpl.lin"
DEFAULT_OUTPUT = ROOT / "docs/reports/lock_ho2_saito_expanded_fit_20261015.json"
JPL_SOURCE = "https://spec.jpl.nasa.gov/ftp/pub/catalog/archive/c033001.lin"
JPL_FULL_SHA256 = "82c7f68ecd5e40c900f96eb4f1f778eaa07a69cac46bad305ffacca969087bfc"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state(values, offset):
    N, Ka, Kc, j_code, F = values[offset : offset + 5]
    return {"N": N, "Ka": Ka, "Kc": Kc, "two_J": 2 * j_code - 1, "two_F": 2 * F}


def _observations(path: Path):
    groups = defaultdict(list)
    for raw in path.read_text(encoding="utf-8").splitlines():
        fields, reference = raw.split("/", 1)
        tokens = fields.split()
        quantum = tuple(int(value) for value in tokens[:10])
        frequency, uncertainty, component_weight = map(float, tokens[10:13])
        groups[(frequency, uncertainty, reference.strip())].append((component_weight, quantum))
    return [
        {
            "label": f"Saito-HO2-{index + 1:02d}",
            "dataset": reference,
            "frequency_MHz": frequency,
            "uncertainty_MHz": uncertainty,
            "components": [
                {
                    "lower": _state(quantum, 5),
                    "upper": _state(quantum, 0),
                    "weight": weight,
                }
                for weight, quantum in components
            ],
        }
        for index, ((frequency, uncertainty, reference), components) in enumerate(groups.items())
    ]


def build_fit(lines: Path = DEFAULT_LINES):
    published = json.loads(
        (ROOT / "tests/fixtures/lock/ho2_chance_1995.json").read_text(encoding="utf-8")
    )
    electron = published["spin_hyperfine"]["electron"]
    proton = published["spin_hyperfine"]["nuclei"][0]
    # The later JPL archive values provide the starting point.  The Saito-only
    # comparison varies B, C and all quartic terms together with spin/hyperfine
    # constants, matching the effective-Hamiltonian freedom of an SPFIT run.
    rotor = NativeRotorParameters(
        610273.080837168,
        33513.7705293567,
        31671.690476385,
        (
            -0.115314314999399,
            -3.45468285958303,
            -123.57386142231,
            -0.00611477323386208,
            -0.000806826251918652,
        ),
        reduction="A",
        representation="Ir",
    )
    model = SpinHyperfineModel(
        electron=ElectronSpin(
            electron["two_S"],
            electron["isotropic_spin_rotation_MHz"],
            tuple(electron["anisotropic_spin_rotation_tensor_MHz"]),
        ),
        nuclei=(
            NuclearSpin(
                "H",
                1,
                fermi_contact_MHz=proton["fermi_contact_MHz"],
                electron_nuclear_dipolar_tensor_MHz=tuple(
                    proton["electron_nuclear_dipolar_tensor_MHz"]
                ),
            ),
        ),
    )
    variables = [
        ("B", "rotor.B_MHz", 10.0),
        ("C", "rotor.C_MHz", 10.0),
        ("Delta_J", "rotor.quartic_MHz.0", 0.1),
        ("Delta_JK", "rotor.quartic_MHz.1", 0.1),
        ("Delta_K", "rotor.quartic_MHz.2", 0.1),
        ("delta_1", "rotor.quartic_MHz.3", 0.01),
        ("delta_2", "rotor.quartic_MHz.4", 0.01),
        ("epsilon_iso", "electron.isotropic_spin_rotation_MHz", 100.0),
        ("epsilon_aa", "electron.anisotropic_spin_rotation_tensor_MHz.aa", 100.0),
        ("epsilon_bb", "electron.anisotropic_spin_rotation_tensor_MHz.bb", 100.0),
        ("epsilon_ab", "electron.anisotropic_spin_rotation_tensor_MHz.ab", 10.0),
        ("a_F", "nucleus:H.fermi_contact_MHz", 10.0),
        ("T_aa", "nucleus:H.electron_nuclear_dipolar_tensor_MHz.aa", 10.0),
        ("T_bb", "nucleus:H.electron_nuclear_dipolar_tensor_MHz.bb", 10.0),
        ("T_ab", "nucleus:H.electron_nuclear_dipolar_tensor_MHz.ab", 10.0),
    ]
    request = {
        "schema": "matrix.lock.spectral_fit.v1",
        # Rank-2 spin terms couple N to N+2; two guard manifolds prevent a
        # truncation shift in the highest observed N=10 states.
        "n_values": list(range(13)),
        "variables": [
            {"name": name, "path": path, "scale": scale} for name, path, scale in variables
        ],
        "observations": _observations(lines),
        "options": {
            "tracking": "overlap",
            "jacobian": "hellmann_feynman",
            "assembly_backend": "compiled",
            "diagonalizer_backend": "numpy",
            "max_nfev": 200,
        },
    }
    result = fit_assigned_spectrum(rotor, model, request).to_dict()
    result["validation"] = {
        "dataset": "complete 34-line Saito 1977 subset from the JPL HO2 SPFIT archive",
        "jpl_source": JPL_SOURCE,
        "jpl_full_sha256": JPL_FULL_SHA256,
        "vendored_subset": str(lines.relative_to(ROOT)),
        "vendored_subset_sha256": _sha256(lines),
        "source_reference": "S. Saito, Journal of Molecular Spectroscopy 65, 229-238 (1977)",
        "model_scope": "B, C, five quartic distortion and eight spin/hyperfine constants fitted; A and sextic terms fixed",
        "reference_engine": "JPL SPFIT/SPCAT archive line file",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=Path, default=DEFAULT_LINES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_fit(args.lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"status: {report['status']}")
    return int(
        args.check
        and (report["status"] != "converged" or report["metrics"]["rms_residual_MHz"] > 0.25)
    )


if __name__ == "__main__":
    raise SystemExit(main())
