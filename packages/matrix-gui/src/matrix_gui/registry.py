from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import unicodedata


@dataclass(frozen=True)
class MatrixToolWindowSpec:
    """Declarative ownership and launch metadata for one MATRIX tool window."""

    key: str
    title: str
    package: str
    description: str
    required_sections: tuple[str, ...] = ()
    optional_sections: tuple[str, ...] = ()
    owned_sections: tuple[str, ...] = ()
    primary_command: tuple[str, ...] = ()
    compatibility_commands: tuple[tuple[str, ...], ...] = ()
    compatibility_sections: tuple[str, ...] = ()
    status: str = "available"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


MATRIX_TOOL_WINDOWS: tuple[MatrixToolWindowSpec, ...] = (
    MatrixToolWindowSpec(
        key="oracle",
        title="ORACLE",
        package="matrix-oracle",
        description=(
            "Import and continuous molecular perception: symmetry, topology, rings, "
            "atomic descriptors, synthons, redundant PIC/B and structural improvement."
        ),
        optional_sections=(
            "SOURCE",
            "BASIC",
            "SYMMETRY",
            "TOPOLOGY",
            "SYNTHONS",
            "PRIMITIVES",
            "ACCURACY_LADDER_REFINEMENT",
        ),
        owned_sections=(
            "SOURCE",
            "BASIC",
            "SYMMETRY",
            "TOPOLOGY",
            "SYNTHONS",
            "PRIMITIVES",
            "ACCURACY_LADDER_REFINEMENT",
        ),
        primary_command=("oracle", "analyze"),
        compatibility_commands=(("link", "preprocess"), ("topology", "report")),
    ),
    MatrixToolWindowSpec(
        key="apoc",
        title="APOC",
        package="matrix-apoc",
        description=(
            "Normalize QM wavefunctions and density-derived observables into CM5 charges, "
            "Mayer bond orders and backend-independent electronic-state contracts."
        ),
        optional_sections=("ORBITALS", "ELECTRONIC"),
        owned_sections=("QM_POPULATION",),
        primary_command=("apoc", "analyze"),
    ),
    MatrixToolWindowSpec(
        key="fragments",
        title="FRAGMENTS",
        package="matrix-fragments",
        description=(
            "Plan topology-backed fragments, assign electronic states, construct interaction "
            "centres and assemble molecules from overlapping library fragments."
        ),
        required_sections=("TOPOLOGY", "SYNTHONS"),
        optional_sections=("PRIMITIVES",),
        owned_sections=("FRAGMENTS",),
        primary_command=("fragments", "build"),
    ),
    MatrixToolWindowSpec(
        key="smith",
        title="SMITH",
        package="matrix-smith",
        description=(
            "Build and inspect frozen ESALC coordinates, fragment coordinates, pseudo-bonds, "
            "SYCART state and Gaussian-compatible exports."
        ),
        required_sections=("BASIC", "SYMMETRY", "TOPOLOGY", "SYNTHONS"),
        optional_sections=("FRAGMENTS", "SONIC_SEMANTIC"),
        owned_sections=("GIC", "SYCART", "SONIC_SEMANTIC"),
        primary_command=("smith", "build"),
        compatibility_commands=(("gicforge", "build"),),
    ),
    MatrixToolWindowSpec(
        key="architect",
        title="ARCHITECT",
        package="matrix-architect",
        description=(
            "Construct and inspect ZAFF force fields; fit weighted and exactly constrained "
            "energy, residual and multi-component property surfaces with numerical diagnostics."
        ),
        required_sections=("PRIMITIVES", "SYNTHONS", "CARTESIAN_HESSIAN"),
        optional_sections=(
            "GIC",
            "SYCART",
            "ACCURACY_LADDER_REFINEMENT",
            "ELECTRONIC",
            "QM_PROPERTIES",
        ),
        owned_sections=("ZAFF_FORCE_FIELD", "PROPERTY_SURFACE"),
        primary_command=("architect", "build"),
        compatibility_sections=("PIC_FORCE_FIELD",),
    ),
    MatrixToolWindowSpec(
        key="link",
        title="LINK",
        package="matrix-link",
        description=(
            "ESALC-based minimum/TS and partial optimization, Cartesian realization "
            "and E/G/H evaluation for SENTINEL-selected points."
        ),
        required_sections=("BASIC", "GIC"),
        optional_sections=("SYCART",),
        owned_sections=("LINK",),
        primary_command=("link",),
        status="implemented",
    ),
    MatrixToolWindowSpec(
        key="sentinel",
        title="SENTINEL",
        package="matrix-sentinel",
        description=(
            "Restartable sequential, genetic, replica-exchange and force-biased Monte Carlo "
            "selection of PES and conformer-search points through LINK–SENTINEL v1."
        ),
        required_sections=("BASIC", "GIC"),
        optional_sections=("FRAGMENTS", "SYCART"),
        primary_command=("sentinel", "run"),
    ),
    MatrixToolWindowSpec(
        key="morpheus",
        title="MORPHEUS",
        package="matrix-morpheus",
        description=(
            "Semiexperimental structural refinement, isotopologue observations, constraints, "
            "diagnostics and multi-structure models."
        ),
        required_sections=("ISOTOPOLOGUES",),
        optional_sections=("GIC", "SYCART"),
        owned_sections=("ISOTOPOLOGUES", "MORPHEUS"),
        primary_command=("semiexp",),
    ),
    MatrixToolWindowSpec(
        key="trinity",
        title="TRINITY",
        package="matrix-trinity; matrix-gf; matrix-dvr; matrix-vpt2-vci",
        description=(
            "ESALC-consuming harmonic and anharmonic spectroscopy: field construction "
            "from direct QM data or ARCHITECT/ZAFF, GF/PED, DVR, VPT2 and VCI."
        ),
        required_sections=("BASIC", "GIC"),
        optional_sections=("CARTESIAN_HESSIAN", "QFF", "GF_PED", "DVR", "VPT2_VCI"),
        owned_sections=("GF_PED", "DVR", "VPT2_VCI"),
        primary_command=("gf",),
        compatibility_commands=(("dvr",), ("vpt2-vci",)),
    ),
    MatrixToolWindowSpec(
        key="rotational_spectroscopy",
        title="LOCK Studio",
        package="matrix-rovib",
        description=(
            "WMS-Rot-inspired desktop front end for LOCK: model preparation, rigid and "
            "large-amplitude rovibrational spectra, assignment, fit and diagnostics."
        ),
        required_sections=("BASIC",),
        optional_sections=("ROTATIONAL", "DELTABVIB", "Q_CENT", "CORIOLIS"),
        owned_sections=("ROTATIONAL", "ROTATIONAL_SPECTRUM"),
        primary_command=("rovib", "rotational"),
        compatibility_commands=(("lock", "rotor-spectrum"), ("rovib", "wmsrot-run")),
    ),
    MatrixToolWindowSpec(
        key="vibrational_spectroscopy",
        title="Vibrational Spectroscopy",
        package="matrix-rovib",
        description=(
            "Harmonic, anharmonic and hybrid IR, Raman, VCD and ROA spectra with "
            "publication-ready plots and tabular exports."
        ),
        required_sections=("VIBRATIONAL",),
        optional_sections=("NORMAL_MODES", "GF_PED", "DVR", "VPT2_VCI"),
        owned_sections=("VIBRATIONAL_SPECTRUM",),
        primary_command=("rovib", "vib-spectrum"),
    ),
    MatrixToolWindowSpec(
        key="bane",
        title="BANE",
        package="matrix-kinetics",
        description="Barrierless and Activated Network Evaluation: A for SCT--SCTST, "
                    "B for variational capture, N for chemical master equations.",
        required_sections=(),
        optional_sections=("BASIC", "VIBRATIONAL", "KINETICS", "MASTER_EQUATION"),
        owned_sections=("KINETICS", "MASTER_EQUATION"),
        primary_command=("bane",),
        compatibility_commands=(("kinetics", "single"), ("kinetics", "master-equation")),
    ),
    MatrixToolWindowSpec(
        key="thermochemistry_kinetics",
        title="Thermochemistry / State Counting",
        package="matrix-thermo; matrix-rovib",
        description=(
            "Thermochemical functions, partition functions, vibrational and "
            "rovibrational density and cumulative number of states, including TS handling."
        ),
        required_sections=("BASIC",),
        optional_sections=("ROTATIONAL", "VIBRATIONAL", "THERMO"),
        owned_sections=("THERMO",),
        primary_command=("thermo",),
        compatibility_commands=(
            ("rovib", "dos"),
            ("rovib", "dos-rovib"),
            ("kinetics", "single"),
        ),
    ),
)


def matrix_tool_windows() -> tuple[MatrixToolWindowSpec, ...]:
    return MATRIX_TOOL_WINDOWS


def matrix_tool_window(key: str) -> MatrixToolWindowSpec:
    normalized = key.strip().lower().replace("-", "_")
    aliases = {
        "gicforge": "smith",
        "smith": "smith",
        "sefit": "morpheus",
        "gf": "trinity",
        "sonic": "smith",
        "zaff": "architect",
        "population": "apoc",
        "nano_lego": "fragments",
        "conformer": "sentinel",
        "rotational": "rotational_spectroscopy",
        "rotspec": "rotational_spectroscopy",
        "lock": "rotational_spectroscopy",
        "sati": "trinity",
        "vibrational": "vibrational_spectroscopy",
        "vibspec": "vibrational_spectroscopy",
        "thermo": "thermochemistry_kinetics",
        "kinetics": "bane",
        "master_equation": "bane",
        "dos": "thermochemistry_kinetics",
    }
    normalized = aliases.get(normalized, normalized)
    for spec in MATRIX_TOOL_WINDOWS:
        if spec.key == normalized or spec.title.lower() == normalized:
            return spec
    raise KeyError(f"unknown MATRIX GUI tool: {key}")


def workflow_tool_window_key(tool_contract_key: str) -> str:
    """Map one workflow/tool contract owner to its canonical desktop window."""
    normalized = tool_contract_key.strip().lower().replace("-", "_")
    aliases = {
        "import": "oracle",
        "gicforge": "smith",
        "qm_adapters": "oracle",
        "gf": "trinity",
        "vpt2_vci": "trinity",
        "dvr": "trinity",
        "rovib": "rotational_spectroscopy",
        "thermo": "thermochemistry_kinetics",
        "kinetics": "bane",
        "master_equation": "bane",
    }
    key = aliases.get(normalized, normalized)
    return matrix_tool_window(key).key


def requested_tool_window_key(message: str) -> str | None:
    """Resolve an explicit KEYMAKER request to open a scientific panel."""

    normalized = unicodedata.normalize("NFKD", str(message).casefold())
    normalized = "".join(character for character in normalized if not unicodedata.combining(character))
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized).strip()
    lock_aliases = ("lock studio", "lockstudio", "studio lock")
    open_verbs = ("apri", "aprire", "avvia", "avviare", "mostra", "open", "launch", "show")
    if normalized in lock_aliases or (
        any(alias in normalized for alias in lock_aliases)
        and any(re.search(rf"\b{verb}\b", normalized) for verb in open_verbs)
    ):
        return "rotational_spectroscopy"
    return None
