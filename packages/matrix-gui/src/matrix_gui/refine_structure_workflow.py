"""Keymaker orchestration for the complete initial-structure/ZAFF0 protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from matrix_architect import (
    WHOLE_MOLECULE_L0_MAX_HEAVY_ATOMS,
    build_initial_geometry_and_zaff0,
)
from matrix_chem import read_xyz
from matrix_oracle import (
    InitialStructurePreparation,
    OracleElectronicPopulationWorkflow,
    PopulationFragmentResult,
    RefinedStructure,
    complete_refined_structure,
    create_portable_l0_population_workflow,
    refine_structure,
)


def run_complete_refine_structure(
    source: Path | str,
    output: Path | str,
    *,
    lcb26_root: Path | str,
    declared_level: str = "AUTO",
    source_kind: str = "auto",
    fragment_limit: int = 5,
    allow_invalid: bool = False,
    strict: bool = False,
    charge: int = 0,
    multiplicity: int = 1,
    population_workflow: OracleElectronicPopulationWorkflow | None = None,
    population_fragments: Sequence[PopulationFragmentResult] = (),
    population_cache_directory: Path | str | None = None,
    threads: int | None = None,
    population_strategy: str = "qm",
) -> RefinedStructure:
    """Run owner tools in sequence without putting science in Keymaker.

    ORACLE constructs the LCB26/weighted-B preconformer; ARCHITECT owns the
    ZAFF0 build; SMITH constructs SONICs once and LINK/ZAFF relax only the
    selected soft exocyclic SONICs.  ORACLE then refreshes the final report.
    """

    if int(multiplicity) < 1:
        raise ValueError("multiplicity must be a positive integer")
    refined = refine_structure(
        source,
        output,
        lcb26_root=lcb26_root,
        declared_level=declared_level,
        source_kind=source_kind,
        fragment_limit=fragment_limit,
        allow_invalid=allow_invalid,
        strict=strict,
    )
    if _is_complete_cached_result(
        refined, charge=int(charge), multiplicity=int(multiplicity)
    ):
        return refined

    preparation = InitialStructurePreparation(**refined.initial_structure)
    geometry = read_xyz(Path(refined.output_xyz))
    heavy_atoms = sum(atom != "H" for atom in geometry.atoms)
    strategy = str(population_strategy).strip().casefold().replace("-", "_")
    if strategy in {"qm", "cm5_mayer", "qm_cm5_mayer"}:
        strategy = "qm"
    elif strategy in {"empirical", "electronegativity_pauling", "geometry_only"}:
        strategy = "empirical"
    else:
        raise ValueError("population_strategy must be 'qm' or 'empirical'")
    workflow = population_workflow
    if strategy == "empirical":
        if workflow is not None or population_fragments:
            raise ValueError(
                "empirical ZAFF0 cannot be mixed with QM populations or fragments"
            )
    elif heavy_atoms <= WHOLE_MOLECULE_L0_MAX_HEAVY_ATOMS:
        if population_fragments:
            raise ValueError(
                "whole-molecule L0 and fragment populations cannot be mixed"
            )
        if workflow is None:
            cache = (
                Path(population_cache_directory).expanduser().resolve()
                if population_cache_directory is not None
                else Path(refined.output_xyz).parent / ".matrix-oracle-l0-cache"
            )
            workflow = create_portable_l0_population_workflow(
                cache_directory=cache,
                threads=threads,
            )
    elif workflow is not None:
        raise ValueError(
            "systems above 60 heavy atoms must use validated overlapping L0 fragments"
        )

    build = build_initial_geometry_and_zaff0(
        source,
        refined.output_xyz,
        lcb26_root=lcb26_root,
        population_workflow=workflow,
        population_fragments=population_fragments,
        population_strategy=strategy,
        charge=int(charge),
        multiplicity=int(multiplicity),
        source_kind=refined.source_kind,
        declared_level=declared_level,
        prepared_initial=preparation,
    )
    return complete_refined_structure(
        refined,
        build,
        charge=int(charge),
        multiplicity=int(multiplicity),
    )


def _is_complete_cached_result(
    result: RefinedStructure,
    *,
    charge: int,
    multiplicity: int,
) -> bool:
    quality = result.quality
    build = quality.get("initial_zaff0")
    if not bool(quality.get("initial_zaff0_complete")) or not isinstance(build, dict):
        return False
    validation = result.validation
    if int(validation.get("charge", 0)) != charge:
        return False
    if int(validation.get("multiplicity", 1)) != multiplicity:
        return False
    return all(
        Path(str(build.get(key, ""))).expanduser().is_file()
        for key in ("geometry_xyz", "force_field", "manifest")
    )


__all__ = ["run_complete_refine_structure"]
