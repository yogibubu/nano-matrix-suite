"""Replay two bounded examples using the installed nano-MATRIX packages."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


EXAMPLES = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def keymaker(*args):
    subprocess.run(
        [sys.executable, "-I", "-m", "matrix_gui.keymaker_cli", *map(str, args)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def formaldehyde(output):
    inputs = EXAMPLES / "formaldehyde"
    request = read_json(inputs / "request-template.json")
    request.update(
        bundle=str(inputs / request["bundle"]),
        outdir=str(output),
        allowed_compute_hosts=[platform.node()],
    )
    request_path = output.parent / "formaldehyde-request.json"
    request_path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    keymaker("--thermal-rovibrational", request_path)

    result = read_json(output / "result.json")
    reference = read_json(inputs / "reference.json")
    if result["protocol_id"] != "trinity-lock-thermal-absorption.v1":
        raise RuntimeError("Unexpected KeyMaker protocol")
    if result["new_electronic_jobs"] != 0 or result["j_max"] != request["j_max"]:
        raise RuntimeError("The replay left its declared scope")
    (measured,) = result["comparisons"]
    expected = reference["comparison"]
    for field in ("name", "numerator_lines", "denominator_lines"):
        if measured[field] != expected[field]:
            raise RuntimeError(f"Unexpected formaldehyde line selection: {field}")
    np.testing.assert_allclose(measured["ratio"], expected["ratio"], **reference["ratio_tolerance"])
    print(f"Formaldehyde: J <= {result['j_max']}, archived line ratio {measured['ratio']:.12g}")


def water_api(inputs, settings, output):
    # The example contracts a small saved table. The production CLI keeps its
    # compute-host check and can be exercised separately with --sparks-cli.
    from scipy.constants import physical_constants

    from matrix_sparks import ContinuumDipoleTable, fixed_photon_photoelectron_lines
    from matrix_sparks.continuum import RealSphericalChannels

    with np.load(inputs / "continuum.npz", allow_pickle=False) as continuum, np.load(
        inputs / "nuclear.npz", allow_pickle=False
    ) as nuclear:
        continuum_basis = str(continuum["operator_basis_id"])
        if not continuum_basis or continuum_basis != str(nuclear["operator_basis_id"]):
            raise ValueError("The saved continuum and nuclear operator bases differ")
        provider = ContinuumDipoleTable(continuum["energies_hartree"], continuum["coefficients"])
        result = fixed_photon_photoelectron_lines(
            np.asarray([settings["photon_energy_eV"]])
            / physical_constants["Hartree energy in eV"][0],
            nuclear["transition_energies_hartree"],
            nuclear["nuclear_moments"],
            provider,
            populations=nuclear["populations"] if "populations" in nuclear else None,
            channel_multiplicity=settings["channel_multiplicity"],
            angular_channels=RealSphericalChannels(continuum["channels"]),
            residual_charge=settings["residual_charge"],
        )
    np.savez_compressed(output, **{key: value for key, value in result.items() if isinstance(value, np.ndarray)})


def water(output, sparks_cli):
    inputs = EXAMPLES / "water"
    settings = read_json(inputs / "settings.json")
    if sparks_cli:
        keymaker(
            "--sparks-photoelectron",
            "--continuum", inputs / "continuum.npz",
            "--nuclear", inputs / "nuclear.npz",
            "--photon-energies-ev", settings["photon_energy_eV"],
            "--channel-multiplicity", settings["channel_multiplicity"],
            "--residual-charge", settings["residual_charge"],
            "--output", output,
        )
    else:
        keymaker("--sparks-photoelectron", "--help")
        water_api(inputs, settings, output)

    with np.load(output, allow_pickle=False) as actual, np.load(
        inputs / "reference-lines.npz", allow_pickle=False
    ) as expected:
        line_count = len(actual["transition_energies_hartree"])
        if line_count != settings["reference_line_count"]:
            raise RuntimeError(f"Unexpected number of photoelectron lines: {line_count}")
        np.testing.assert_array_equal(actual["open_channels"], expected["open_channels"])
        for field in ("cross_sections_Mb", "beta", "electron_energies_hartree"):
            if actual[field].shape != expected[field].shape:
                raise RuntimeError(f"Unexpected shape of {field}")
            np.testing.assert_allclose(actual[field], expected[field], **settings["tolerance"])
    print(f"Water: {line_count} photoelectron lines at {settings['photon_energy_eV']} eV match the archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for replay outputs")
    parser.add_argument(
        "--sparks-cli", action="store_true",
        help="Use the KeyMaker SPARKS command on an authorized compute host",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    formaldehyde(output / "formaldehyde")
    water(output / "water-lines.npz", args.sparks_cli)


if __name__ == "__main__":
    main()
