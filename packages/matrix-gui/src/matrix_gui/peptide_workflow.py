"""Thin Keymaker orchestration adapter for ORACLE peptide construction."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from matrix_oracle import PeptideBuild, build_peptide


def run_build_peptide(
    sequence: str | Sequence[str],
    output: Path | str,
    *,
    lcb26_root: Path | str,
    n_terminus: str = "amine",
    c_terminus: str = "carboxylic_acid",
    conformation: str = "fully_extended",
    residue_states: Mapping[int, str] | None = None,
    backbone_angles: Mapping[int, Mapping[str, float]] | None = None,
    sidechain_angles: Mapping[int, Sequence[float]] | None = None,
    multiplicity: int = 1,
) -> PeptideBuild:
    """Delegate peptide chemistry to ORACLE without duplicating algorithms."""

    return build_peptide(
        sequence,
        output,
        lcb26_root=lcb26_root,
        n_terminus=n_terminus,
        c_terminus=c_terminus,
        conformation=conformation,
        residue_states=residue_states,
        backbone_angles=backbone_angles,
        sidechain_angles=sidechain_angles,
        multiplicity=multiplicity,
    )


__all__ = ["run_build_peptide"]
