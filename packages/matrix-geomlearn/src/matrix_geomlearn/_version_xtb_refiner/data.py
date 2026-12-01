"""Torch-facing dataset utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import torch

from .chemistry import valence_quartets


DESCRIPTOR_KEYS = (
    "log_delocalization",
    "coordination",
    "rigidity",
    "weighted_degree",
    "degree",
    "hbond_donor_strength",
    "hbond_hydrogen_strength",
    "hbond_acceptor_strength",
    "hbond_count",
)


def load_records(path: Path, split: str | None = None) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if split is None or record["split"] == split:
                records.append(record)
    return records


def kabsch_align(mobile: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Rigidly align row-vector coordinates without permitting reflection."""
    mobile_center = mobile.mean(dim=0, keepdim=True)
    reference_center = reference.mean(dim=0, keepdim=True)
    x = mobile - mobile_center
    y = reference - reference_center
    u, _, vh = torch.linalg.svd(x.transpose(0, 1) @ y)
    correction = torch.ones(3, dtype=mobile.dtype, device=mobile.device)
    correction[-1] = torch.sign(torch.det(u @ vh))
    rotation = u @ torch.diag(correction) @ vh
    return x @ rotation + reference_center


def tensorize(record: dict[str, Any], device: torch.device) -> dict[str, Any]:
    source = torch.tensor(record["hpcs2"], dtype=torch.float32, device=device)
    # Preserve input precision BEFORE conversion to the network's float32.
    # MPS has no float64 support; keep this auxiliary geometry on CPU there.
    precise_device = torch.device('cpu') if device.type == 'mps' else device
    source_precise = torch.tensor(record["hpcs2"], dtype=torch.float64, device=precise_device)
    target = torch.tensor(record["pcs2"], dtype=torch.float32, device=device)
    bonds = torch.tensor([x["atoms"] for x in record["bonds"]], dtype=torch.long, device=device)
    bond_orders = torch.tensor(
        [x["pauling_order"] for x in record["bonds"]], dtype=torch.float32, device=device
    )
    angles = torch.tensor(record["angles"], dtype=torch.long, device=device)
    if not record["angles"]:
        angles = torch.empty((0, 3), dtype=torch.long, device=device)
    bond_atoms = [tuple(row["atoms"]) for row in record["bonds"]]
    quartets_data = record.get(
        "quartets", valence_quartets(len(record["atomic_numbers"]), bond_atoms)
    )
    quartets = torch.tensor(quartets_data, dtype=torch.long, device=device)
    if not quartets_data:
        quartets = torch.empty((0, 4), dtype=torch.long, device=device)
    descriptors = torch.tensor(
        [[row[key] for key in DESCRIPTOR_KEYS] for row in record["atom_descriptors"]],
        dtype=torch.float32,
        device=device,
    )
    # Fixed, physically motivated scaling. It avoids fitting statistics on the
    # validation/test sets and keeps the compact model stable.
    scales = torch.tensor([4.0, 17.0, 1.0, 4.0, 4.0, 1.0, 1.0, 1.0, 3.0], device=device)
    hydrogen_bonds_data = record.get("hydrogen_bonds", [])
    hydrogen_bonds = torch.tensor(
        [row["atoms"] for row in hydrogen_bonds_data], dtype=torch.long, device=device
    )
    hydrogen_bond_features = torch.tensor(
        [
            [row["score"], row["angle_cosine"], row["h_acceptor_distance"] / 3.2]
            for row in hydrogen_bonds_data
        ],
        dtype=torch.float32,
        device=device,
    )
    if not hydrogen_bonds_data:
        hydrogen_bonds = torch.empty((0, 3), dtype=torch.long, device=device)
        hydrogen_bond_features = torch.empty((0, 3), dtype=torch.float32, device=device)
    return {
        "name": record["name"],
        "z": torch.tensor(record["atomic_numbers"], dtype=torch.long, device=device),
        "mass": torch.tensor(record["masses"], dtype=torch.float32, device=device).unsqueeze(-1) / 35.5,
        "descriptors": descriptors / scales,
        "source": source,
        "source_precise": source_precise,
        "target": target,
        "bonds": bonds,
        "bond_orders": bond_orders,
        "angles": angles,
        "quartets": quartets,
        "hydrogen_bonds": hydrogen_bonds,
        "hydrogen_bond_features": hydrogen_bond_features,
        "batch": torch.zeros(len(record["atomic_numbers"]), dtype=torch.long, device=device),
        "molecule_count": 1,
    }


def tensorize_batch(records: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Build a disconnected batch while preserving per-molecule Kabsch alignment."""
    samples = [tensorize(record, device) for record in records]
    atom_keys = ("z", "mass", "descriptors", "source", "source_precise", "target")
    result: dict[str, Any] = {key: torch.cat([sample[key] for sample in samples]) for key in atom_keys}
    result["name"] = [sample["name"] for sample in samples]
    result["batch"] = torch.cat(
        [torch.full((sample["z"].shape[0],), i, dtype=torch.long, device=device) for i, sample in enumerate(samples)]
    )
    offsets = []
    offset = 0
    for sample in samples:
        offsets.append(offset)
        offset += sample["z"].shape[0]

    def shifted(key: str, width: int) -> torch.Tensor:
        chunks = [sample[key] + offsets[i] for i, sample in enumerate(samples) if sample[key].numel()]
        return torch.cat(chunks) if chunks else torch.empty((0, width), dtype=torch.long, device=device)

    result["bonds"] = shifted("bonds", 2)
    result["angles"] = shifted("angles", 3)
    result["quartets"] = shifted("quartets", 4)
    result["hydrogen_bonds"] = shifted("hydrogen_bonds", 3)
    result["bond_orders"] = torch.cat([sample["bond_orders"] for sample in samples])
    hb_features = [sample["hydrogen_bond_features"] for sample in samples if sample["hydrogen_bond_features"].numel()]
    result["hydrogen_bond_features"] = (
        torch.cat(hb_features)
        if hb_features
        else torch.empty((0, 3), dtype=torch.float32, device=device)
    )
    result["molecule_count"] = len(samples)
    return result


def iter_tensors(
    records: list[dict[str, Any]], device: torch.device
) -> Iterator[dict[str, Any]]:
    for record in records:
        yield tensorize(record, device)
