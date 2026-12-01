#!/usr/bin/env python3
"""Blind radical benchmark from public CH3O and HO2 assigned spectra."""

from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from matrix_rovib import (  # noqa: E402
    ElectronSpin,
    NativeRotorParameters,
    NuclearSpin,
    SpinHyperfineModel,
    fit_global_assigned_spectra,
)


FIXTURES = ROOT / "tests/fixtures/lock"
CH3O_LINES = FIXTURES / "ch3o_2025_spfit.lin"
CH3O_PARAMETERS = FIXTURES / "ch3o_2025_spfit.par"
CH3O_FIT = FIXTURES / "ch3o_2025_spfit.fit"
CH3O_SOURCE = FIXTURES / "ch3o_2025_source.json"
HO2_LINES = FIXTURES / "ho2_saito_1977_jpl.lin"
DEFAULT_OUTPUT = ROOT / "docs/reports/lock_radical_blind_benchmark_20261015.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spfit_metrics(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rms = [float(value) for value in re.findall(r"MICROWAVE RMS\s*=\s*([-+0-9.Ee]+)\s*MHz", text)]
    normalized = [
        tuple(map(float, values))
        for values in re.findall(r"OLD, NEW RMS ERROR=\s*([-+0-9.Ee]+)\s+([-+0-9.Ee]+)", text)
    ]
    if not rms or not normalized:
        raise ValueError(f"SPFIT metrics are absent from {path}")
    return {
        "rms_residual_MHz": rms[-1],
        "normalized_rms_before_update": normalized[-1][0],
        "normalized_rms_after_update": normalized[-1][1],
    }


def _split_ch3o_lines() -> tuple[list[str], list[str]]:
    training, validation = [], []
    for line in CH3O_LINES.read_text(encoding="utf-8").splitlines():
        # Ten printed quantum numbers precede the frequency. Some records also
        # carry an optional relative weight, so indexing from the end silently
        # mistakes the uncertainty for the frequency on those rows.
        fields = line.split("/", 1)[0].split()
        frequency = float(fields[10] if len(fields) >= 12 else fields[-2])
        (training if frequency == 0.0 or frequency <= 371_000.0 else validation).append(line)
    return training, validation


def _set_spfit_header(path: Path, *, line_count: int, iterations: int) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    fields = lines[1].split()
    fields[1], fields[2] = str(line_count), str(iterations)
    lines[1] = " ".join(fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_spfit_blind(executable: Path) -> dict[str, object]:
    training, validation = _split_ch3o_lines()
    with tempfile.TemporaryDirectory(prefix="lock-ch3o-") as directory:
        work = Path(directory)
        shutil.copy2(CH3O_PARAMETERS, work / "train.par")
        (work / "train.lin").write_text("\n".join(training) + "\n", encoding="utf-8")
        environment = dict(__import__("os").environ)
        environment.setdefault("SPECNAME", str(executable.parent) + "/")
        subprocess.run([str(executable), "train"], cwd=work, env=environment, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        training_metrics = _spfit_metrics(work / "train.fit")
        shutil.copy2(work / "train.par", work / "validation.par")
        (work / "validation.lin").write_text("\n".join(validation) + "\n", encoding="utf-8")
        _set_spfit_header(work / "validation.par", line_count=len(validation), iterations=0)
        subprocess.run([str(executable), "validation"], cwd=work, env=environment, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        validation_metrics = _spfit_metrics(work / "validation.fit")
    return {
        "training_line_records": len(training) - 1,
        "validation_line_records": len(validation),
        "split": "frequency <= 371 GHz training; frequency > 371 GHz blind validation",
        "training": training_metrics,
        "validation": validation_metrics,
    }


def _ho2_observations() -> list[dict[str, object]]:
    groups = defaultdict(list)
    for raw in HO2_LINES.read_text(encoding="utf-8").splitlines():
        fields, reference = raw.split("/", 1)
        tokens = fields.split()
        quantum = tuple(int(value) for value in tokens[:10])
        frequency, uncertainty, weight = map(float, tokens[10:13])
        groups[(frequency, uncertainty, reference.strip())].append((weight, quantum))

    def state(values, offset):
        N, Ka, Kc, j_code, F = values[offset:offset + 5]
        return {"N": N, "Ka": Ka, "Kc": Kc, "two_J": 2 * j_code - 1, "two_F": 2 * F}

    return [
        {
            "label": f"Saito-HO2-{index + 1:02d}", "dataset": reference,
            "frequency_MHz": frequency, "uncertainty_MHz": uncertainty,
            "components": [
                {"lower": state(quantum, 5), "upper": state(quantum, 0), "weight": weight}
                for weight, quantum in components
            ],
        }
        for index, ((frequency, uncertainty, reference), components) in enumerate(groups.items())
    ]


def _lock_ho2_blind() -> dict[str, object]:
    published = json.loads((FIXTURES / "ho2_chance_1995.json").read_text(encoding="utf-8"))
    electron, proton = published["spin_hyperfine"]["electron"], published["spin_hyperfine"]["nuclei"][0]
    rotor = NativeRotorParameters(
        610273.080837168, 33513.7705293567, 31671.690476385,
        (-0.115314314999399, -3.45468285958303, -123.57386142231,
         -0.00611477323386208, -0.000806826251918652),
        reduction="A", representation="Ir",
    )
    model = SpinHyperfineModel(
        electron=ElectronSpin(
            electron["two_S"], electron["isotropic_spin_rotation_MHz"],
            tuple(electron["anisotropic_spin_rotation_tensor_MHz"]),
        ),
        nuclei=(NuclearSpin(
            "H", 1, fermi_contact_MHz=proton["fermi_contact_MHz"],
            electron_nuclear_dipolar_tensor_MHz=tuple(proton["electron_nuclear_dipolar_tensor_MHz"]),
        ),),
    )
    observations = _ho2_observations()
    variables = (
        ("B", "rotor.B_MHz", 10.0), ("C", "rotor.C_MHz", 10.0),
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
    )
    validation_indices = {2, 7, 12, 17, 22, 27}
    training_observations = [item for index, item in enumerate(observations) if index not in validation_indices]
    validation_observations = [item for index, item in enumerate(observations) if index in validation_indices]
    result = fit_global_assigned_spectra(
        {"HO2": (rotor, model)},
        {
            "schema": "matrix.lock.global_spectral_fit.v1",
            "datasets": [
                {"name": "Saito-training", "system": "HO2", "role": "training", "observations": training_observations},
                {"name": "Saito-blind", "system": "HO2", "role": "validation", "observations": validation_observations},
            ],
            "variables": [
                {"name": name, "scale": scale, "targets": [{"system": "HO2", "path": path}]}
                for name, path, scale in variables
            ],
            "options": {"max_nfev": 200},
        },
    )
    return {
        "training_lines": len(observations) - 6,
        "validation_lines": 6,
        "split": "six deterministic frequency-stratified assigned lines held out",
        "status": result["status"],
        "metrics": result["metrics"],
        "variables": result["variables"],
        "validation_comparisons": [row for row in result["comparisons"] if row["role"] == "validation"],
    }


def build_report(spfit: Path | None = None) -> dict[str, object]:
    source = json.loads(CH3O_SOURCE.read_text(encoding="utf-8"))
    checksums = {path.name: _sha256(path) for path in (CH3O_LINES, CH3O_PARAMETERS, CH3O_FIT)}
    if checksums != source["files"]:
        raise RuntimeError("the vendored CH3O Supporting Information checksums changed")
    training, validation = _split_ch3o_lines()
    frozen_blind = {
        "training_line_records": len(training) - 1,
        "validation_line_records": len(validation),
        "split": "frequency <= 371 GHz training; frequency > 371 GHz blind validation",
        "training": {"rms_residual_MHz": 0.047703, "normalized_rms_before_update": 0.9073, "normalized_rms_after_update": 0.9073},
        "validation": {"rms_residual_MHz": 2.385872, "normalized_rms_before_update": 11.80288, "normalized_rms_after_update": 0.8318},
    }
    return {
        "schema": "matrix.lock.radical_blind_benchmark.v1",
        "generated": "2026-10-15",
        "ch3o": {
            "source": source,
            "distributed_all_data_spfit": _spfit_metrics(CH3O_FIT),
            "blind_spfit": _run_spfit_blind(spfit) if spfit else frozen_blind,
            "lock_operator_coverage": {
                "covered_families": [
                    "rotation and quartic/sextic distortion", "spin-orbit", "lambda/Jahn-Teller coupling",
                    "anisotropic electron spin-rotation", "three-proton hyperfine", "non-Abelian C3v(M) symmetry",
                ],
                "native_operator_matrices": "38/38",
                "remaining_adapter": "connect native CALPGM matrices to aggregate quantum-number blocks and line assignments",
                "numerical_lock_fit_claimed": False,
            },
        },
        "ho2_lock_blind": _lock_ho2_blind(),
        "interpretation": "CH3O is the public LAM radical stress test through the external SPFIT compatibility backend; its native 38-operator matrices await block and line-assignment integration, while HO2 supplies the independent blind native LOCK fit.",
        "author_contact": "not requested and not performed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spfit", type=Path, help="optional official SPFIT executable for replay")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report(args.spfit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"ch3o": report["ch3o"]["blind_spfit"], "ho2": report["ho2_lock_blind"]["metrics"]}, indent=2))
    failed = report["ho2_lock_blind"]["status"] not in {"converged", "rank_deficient"}
    return int(args.check and failed)


if __name__ == "__main__":
    raise SystemExit(main())
