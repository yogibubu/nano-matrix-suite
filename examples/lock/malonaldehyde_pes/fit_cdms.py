"""QM-predicate LOCK fit of assigned 3-hydroxypropenal CDMS lines."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from matrix_rovib import (
    LocalChannelLevel,
    LocalChannelObservation,
    LocalChannelTransition,
    build_local_channel_fit_setup,
    fit_local_channel_effective_spectrum,
    parse_calpgm_assigned_lines_auto,
    read_calpgm_parameters,
)


SOURCE_URL = (
    "https://cdms.astro.uni-koeln.de/classic/predictions/"
    "pickett/beispiele/3-HP/3-HP.lin"
)
SOURCE_SHA256 = "b6d708cfab064297be9429d20d4d638c1a2cd96c18c88069e50282b55bf3e994"
def _source(path: Path | None) -> tuple[bytes, str]:
    if path is not None:
        payload, source = path.read_bytes(), str(path)
    else:
        with urlopen(SOURCE_URL, timeout=60) as response:
            payload, source = response.read(), SOURCE_URL
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(
            f"CDMS line-list digest mismatch: expected {SOURCE_SHA256}, obtained {digest}"
        )
    return payload, source


def _line_rows(payload: bytes, fit_j_max: int, validation_j_max: int):
    parsed = []
    rows = parse_calpgm_assigned_lines_auto(
        payload.decode("ascii"), source_name="3-HP.lin",
        quantum_names=("J", "Ka", "Kc", "parent"),
    )
    for row in rows:
        upper = LocalChannelLevel(*(row["upper"][key] for key in ("J", "Ka", "Kc", "parent")))
        lower = LocalChannelLevel(*(row["lower"][key] for key in ("J", "Ka", "Kc", "parent")))
        if max(upper.J, lower.J) > validation_j_max:
            continue
        blend_weight = row["weight"]
        parsed.append({
            "source_line": row["source_line"],
            "frequency": row["frequency_MHz"],
            "uncertainty": row["uncertainty_MHz"],
            "weight": blend_weight,
            "transition": LocalChannelTransition(upper, lower, 1.0 if blend_weight is None else blend_weight),
        })
    grouped = {}
    for row in parsed:
        key = (
            ("blend", row["frequency"], row["uncertainty"])
            if row["weight"] is not None
            else ("resolved", row["source_line"])
        )
        grouped.setdefault(key, []).append(row)
    observations = []
    fit_index = 0
    for group in grouped.values():
        row = group[0]
        group_j = max(
            max(item["transition"].upper.J, item["transition"].lower.J) for item in group
        )
        if group_j > fit_j_max:
            role = "validation"
            dataset = "J_extrapolation"
        else:
            role = "validation" if fit_index % 5 == 4 else "training"
            dataset = "fit_range_holdout" if role == "validation" else "fit_range_training"
            fit_index += 1
        observations.append(LocalChannelObservation(
            row["frequency"], row["uncertainty"],
            tuple(item["transition"] for item in group),
            label="CDMS:" + "+".join(str(item["source_line"]) for item in group),
            role=role,
            dataset=dataset,
        ))
    return tuple(observations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--line-list", type=Path)
    parser.add_argument("--fit-j-max", type=int, default=8)
    parser.add_argument("--validation-j-max", type=int, default=10)
    parser.add_argument("--distortion-order", type=int, choices=(4, 6, 8))
    parser.add_argument("--ras-interaction-order", type=int, choices=(0, 2, 4, 6, 8))
    parser.add_argument("--initial-fit", type=Path)
    parser.add_argument("--calpgm-parameters", type=Path)
    parser.add_argument("--max-nfev", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.fit_j_max < 1 or args.validation_j_max < args.fit_j_max:
        raise ValueError("J limits must satisfy 1 <= fit-j-max <= validation-j-max")
    if args.max_nfev < 1:
        raise ValueError("max-nfev must be positive")
    payload, source = _source(args.line_list)
    observations = _line_rows(payload, args.fit_j_max, args.validation_j_max)
    with np.load(args.model) as archive:
        energies = np.asarray(archive["energies_MHz"][:2])
        linear = np.asarray(archive["linear_MHz"][:, :2, :2])
        quadratic = np.asarray(archive["quadratic_MHz"][:, :, :2, :2])
    calpgm_model = (
        None if args.calpgm_parameters is None
        else read_calpgm_parameters(args.calpgm_parameters)
    )
    setup = build_local_channel_fit_setup(
        energies, quadratic, calpgm_model=calpgm_model,
        distortion_order=args.distortion_order,
        ras_interaction_order=args.ras_interaction_order,
    )
    predicates = setup["predicates"]
    ras_interactions = setup["ras_interactions"]
    distortion_order = setup["distortion_order"]
    initial_parameters = (
        None if calpgm_model is None else dict(setup["initial_parameters"])
    )
    if args.initial_fit is not None:
        initial_payload = json.loads(args.initial_fit.read_text())
        resumed_parameters = {
            item["name"]: float(item["value"]) for item in initial_payload["parameters"]
            if item["name"] in predicates
        }
        initial_parameters = dict(initial_parameters or {})
        initial_parameters.update(resumed_parameters)
    result = fit_local_channel_effective_spectrum(
        energies, linear, quadratic, observations, predicates=predicates,
        distortion_order=distortion_order, ras_interactions=ras_interactions,
        initial_parameters=initial_parameters,
        max_nfev=args.max_nfev,
    )
    result.update({
        "source": {
            "line_list": source,
            "canonical_url": SOURCE_URL,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "citation": "H. S. P. Muller et al., Astron. Astrophys. 687, A8 (2024)",
        },
        "selection": {
            "fit_J_max": args.fit_j_max,
            "validation_J_max": args.validation_j_max,
            "validation_rule": (
                "every fifth frequency through fit_J_max, plus all higher-J frequencies"
            ),
            "local_channel_states": 2,
            "distortion_order": distortion_order,
            "ras_interactions": [vars(item) for item in ras_interactions],
            "initial_fit": None if args.initial_fit is None else str(args.initial_fit),
            "calpgm_parameters": (
                None if args.calpgm_parameters is None else {
                    "path": str(args.calpgm_parameters),
                    "sha256": calpgm_model["sha256"],
                }
            ),
            "max_nfev": args.max_nfev,
        },
        "predicate_policy": (
            "QM centers with declared model-discrepancy widths: 20 cm-1 for the gap, "
            "5% (at least 100 MHz) for A/B/C, 0.05 MHz for quartic terms, "
            "1e-6 MHz for sextic terms, and 2e-12 MHz for octic terms when active"
            "; RAS interaction predicates use the contracted QM F amplitude and "
            "order-scaled zero-centered model-discrepancy widths"
        ),
        "scope": (
            "general two-state contracted local-channel fit; low-J qualification only, "
            "with off-diagonal rotation-LAM coefficients fixed at their QM values"
        ),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
