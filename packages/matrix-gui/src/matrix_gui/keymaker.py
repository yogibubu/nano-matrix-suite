"""Conversational project creation and guidance for the MATRIX desktop.

Keymaker deliberately contains no scientific algorithms.  It turns a chemical
question into a persistent, auditable MATRIX workspace and keeps the user's
decisions beside the calculations that they initiate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from .atomic_io import atomic_json_write

from matrix_core.intent import (
    DeterministicIntentCompiler,
    GuardedLanguageIntentCompiler,
    DeterministicPlanAssembler,
    IntentCompilation,
    IntentCompiler,
    IntentRequest,
    read_intent_compilation,
    write_intent_compilation,
)
from matrix_core.workflow import (
    WorkflowPlan,
    read_workflow_plan,
    workflow_recipes,
    workflow_plan_lines,
    write_workflow_plan,
)
from matrix_core.state_contract import sync_state_contract
from matrix_core.environment import (
    MatrixEnvironment,
    default_environment,
    load_runtime_environment,
)
from matrix_core.manifest import sha256_file
from matrix_core.provenance import PROVENANCE_FILENAME, ProvenanceLedger
from matrix_core.project_transaction import PROJECT_LIFECYCLE_FILENAME, ProjectTransaction
from matrix_core.workspace import ensure_workspace, slugify


KEYMAKER_SCHEMA = "matrix.keymaker.project.v1"


MORPHEUS_MSR_REQUEST_TEMPLATE = """Obtain a validated semiexperimental equilibrium structure with MORPHEUS.
Use the MSR input file: [ABSOLUTE PATH TO THE .msr.inp FILE].
The isotopologues and vibrational corrections are already present in the input and must not be recalculated.
Report both the free fit and a constrained fit. Apply only constraints and exclusions that I explicitly confirm; never change scientific thresholds automatically. Use 0.003 angstrom as the maximum aligned structural displacement. Report the retained and excluded rotational constants, the complete SONIC constraints, rank, conditioning, rotational residuals and structural displacements, and produce both a human-readable PDF and a machine-readable comparison contract."""


MORPHEUS_FULL_REQUEST_TEMPLATE = """Obtain a validated semiexperimental equilibrium structure with MORPHEUS.
Starting material: [MOLECULAR GEOMETRY OR FILE] and [DOI OR ABSOLUTE PATH TO THE MICROWAVE PAPER].
Extract the isotopologues, rotational constants and uncertainties for my confirmation; fit and diagnose R0 while the parent vibrational corrections are prepared; then refine the final semiexperimental structure against the independent reference geometry. Report the starting geometry, R0, Kraitchman rs coordinates and rSE with uncertainties, diagnostics and complete provenance. Do not launch a costly calculation or exclude an observation without my explicit confirmation."""


HYBRID_ANHARMONIC_REQUEST_TEMPLATE = """Obtain a validated anharmonic vibrational spectrum with the hybrid DVR/GVPT2 workflow.
Starting structure or MATRIX project: [ABSOLUTE PATH].
Large-amplitude motion: [CHEMICAL DESCRIPTION OR INITIAL SONIC COORDINATE].
Electronic model and state: [METHOD, BASIS, CHARGE, MULTIPLICITY AND EXCITED-STATE ROOT].
Let Keymaker construct and validate the path-mode subspace, prepare the reduced transverse anharmonic calculation, solve the path variationally, and assemble the final spectrum. Stop if the path assignment is ambiguous, a transverse mode retains excessive path character, or the variational domain is not confined. Ask for confirmation before every costly electronic-structure stage and preserve restartable artifacts and complete provenance."""


RING_RECONSTRUCTION_REQUEST_TEMPLATE = """Reconstruct a complete substituted molecular ring with Keymaker.
Starting structure: [ABSOLUTE PATH TO XYZ, SDF, MOL, PDB OR QM OUTPUT].
ORACLE ring index: [ONE-BASED INDEX].
Target: [COMPLETE N-3 CARTESIAN CREMER-POPLE COMPONENT VECTOR IN ANGSTROM].
Let ORACLE identify the complete ring system and the attachment multiplicity of every component after cutting the selected ring. Let SMITH transport every single-anchor component rigidly (including a spiro-connected ring), solve fused and bridged multi-anchor systems as one coupled ring block, reconstruct the selected ring, and reposition every transported component by a proper rotation in its local ring frame. Re-run ORACLE on the complete geometry and reject the result if the CP target, any reference molecular bond, component rigidity or molecular bond graph fails its frozen tolerance. Preserve the reconstructed geometry and the machine-readable audit manifest."""

ONIOM_QMMM_REQUEST_TEMPLATE = """Run an auditable ONIOM QM/MM geometry optimization with LINK.
Starting structure or MATRIX project: [ABSOLUTE PATH].
QM region: [ATOM INDICES OR FRAGMENT DEFINITION]. MM region: [REMAINDER OF SYSTEM].
QM backend and method/basis: [SELECT A CERTIFIED BACKEND, METHOD AND BASIS].
MM backend: resident internal GFN2-FF; the semiempirical layer uses autonomous MATRIX-GFN2. If no
covalent bond is cut, use electrostatic embedding: include the charges of the
complete MM environment in every QM evaluation and optimize all atoms together.
Only for a covalent cut X--Y place a hydrogen on the X--Y axis at the Gaussian
ONIOM fraction (default 0.723 of |XY| from X), recording each cap coordinate.
"""

QM1_QM2_REQUEST_TEMPLATE = """Run an auditable two-level QM1/QM2/MM geometry optimization with LINK.
Starting structure or MATRIX project: [ABSOLUTE PATH].
Define QM1 and QM2 regions and select their certified backends independently.
Use autonomous resident MATRIX-GFN2 for the semiempirical layer and resident internal GFN2-FF for MM. Use
electrostatic embedding by including all MM charges in every QM1/QM2 evaluation
and optimize the full system together
when no covalent bond is cut. At a covalent boundary use Gaussian-style hydrogen
link atoms at 0.723|XY| from X and record the complete boundary map.
"""

ONIOM_QMMM_REQUEST_TEMPLATE_IT = """Esegui con LINK un'ottimizzazione geometrica ONIOM QM/MM verificabile.
Struttura iniziale: [PERCORSO]. Regione QM: [INDICI O FRAMMENTO]. Seleziona backend/metodo/base QM;
per MM usa GFN2-FF interno e per il livello semiempirico usa MATRIX-GFN2 autonomo. Se non si rompe un legame,
usa embedding elettrostatico includendo tutte le cariche MM in ogni calcolo QM e ottimizza
tutti gli atomi; usa link atoms solo su una frontiera covalente X--Y, a 0.723|XY| da X.
"""

QM1_QM2_REQUEST_TEMPLATE_IT = """Esegui con LINK un'ottimizzazione a due livelli QM1/QM2/MM verificabile.
Definisci regioni e backend indipendenti per QM1 e QM2; usa MATRIX-GFN2 per il livello semiempirico e GFN2-FF
interno per MM. In assenza di legami tagliati includi l'embedding elettrostatico di tutte
le cariche MM e ottimizza il sistema completo; alle frontiere covalenti usa idrogeni ONIOM
a 0.723|XY| da X e registra la mappa completa dei legami X--Y.
"""

MORPHEUS_MSR_REQUEST_TEMPLATE_IT = """Ottieni con MORPHEUS una struttura di equilibrio semisperimentale validata.
Usa il file MSR: [PERCORSO ASSOLUTO DEL FILE .msr.inp].
Gli isotopologi e le correzioni vibrazionali sono già presenti nell'input e non devono essere ricalcolati.
Riporta sia il fit libero sia quello vincolato. Applica soltanto vincoli ed esclusioni che confermo esplicitamente; non modificare automaticamente le soglie scientifiche. Usa 0.003 angstrom come massimo spostamento strutturale allineato. Riporta le costanti rotazionali mantenute ed escluse, tutti i vincoli SONIC, rango, condizionamento, residui rotazionali e spostamenti strutturali, producendo sia un PDF leggibile sia un contratto di confronto machine-readable."""

MORPHEUS_FULL_REQUEST_TEMPLATE_IT = """Ottieni con MORPHEUS una struttura di equilibrio semisperimentale validata.
Materiale iniziale: [GEOMETRIA O FILE MOLECOLARE] e [DOI O PERCORSO ASSOLUTO DELL'ARTICOLO DI MICROONDE].
Estrai isotopologi, costanti rotazionali e incertezze per la mia conferma; adatta e diagnostica R0 mentre vengono preparate le correzioni vibrazionali della specie madre; quindi raffina la struttura semisperimentale finale rispetto a una geometria indipendente di alto livello. Riporta geometria iniziale, R0, coordinate rs di Kraitchman e rSE con incertezze, diagnostica e provenienza completa. Non avviare calcoli costosi né escludere osservazioni senza la mia conferma esplicita."""

HYBRID_ANHARMONIC_REQUEST_TEMPLATE_IT = """Ottieni uno spettro vibrazionale anarmonico validato con il workflow ibrido DVR/GVPT2.
Struttura iniziale o progetto MATRIX: [PERCORSO ASSOLUTO].
Moto di grande ampiezza: [DESCRIZIONE CHIMICA O COORDINATA SONIC INIZIALE].
Modello elettronico e stato: [METODO, BASE, CARICA, MOLTEPLICITÀ E ROOT DELLO STATO ECCITATO].
Lascia che KEYMAKER costruisca e validi il sottospazio dei modi di cammino, prepari il calcolo anarmonico trasverso ridotto, risolva variazionalmente il cammino e assembli lo spettro finale. Arresta il workflow se l'assegnazione del cammino è ambigua, un modo trasverso conserva un eccessivo carattere di cammino o il dominio variazionale non è confinato. Chiedi conferma prima di ogni stadio elettronico costoso e conserva artefatti riavviabili e provenienza completa."""

RING_RECONSTRUCTION_REQUEST_TEMPLATE_IT = """Ricostruisci con KEYMAKER un anello molecolare sostituito completo.
Struttura iniziale: [PERCORSO ASSOLUTO DI XYZ, SDF, MOL, PDB O OUTPUT QM].
Indice ORACLE dell'anello: [INDICE A PARTIRE DA UNO].
Obiettivo: [VETTORE COMPLETO DELLE N-3 COMPONENTI CARTESIANE CREMER-POPLE IN ANGSTROM].
Lascia che ORACLE identifichi il sistema di anelli completo e la molteplicità di attacco di ogni componente dopo il taglio dell'anello selezionato. Lascia che SMITH trasporti rigidamente ogni componente con un solo ancoraggio, inclusi gli anelli spiro, risolva i sistemi fusi e a ponte con più ancoraggi come un unico blocco accoppiato, ricostruisca l'anello e riposizioni ogni componente mediante una rotazione propria nel suo riferimento locale. Ripeti ORACLE sulla geometria completa e rifiuta il risultato se l'obiettivo CP, un legame molecolare di riferimento, la rigidità di un componente o il grafo molecolare non rispetta la tolleranza fissata. Conserva la geometria ricostruita e il manifesto di audit machine-readable."""


_REQUEST_TEMPLATES: dict[str, str] = {
    "msr_semiexperimental_refinement": MORPHEUS_MSR_REQUEST_TEMPLATE,
    "semiexperimental_refinement": MORPHEUS_FULL_REQUEST_TEMPLATE,
    "hybrid_anharmonic_spectroscopy": HYBRID_ANHARMONIC_REQUEST_TEMPLATE,
    "ring_reconstruction": RING_RECONSTRUCTION_REQUEST_TEMPLATE,
    "oniom_qmmm_optimization": ONIOM_QMMM_REQUEST_TEMPLATE,
    "qm1_qm2_optimization": QM1_QM2_REQUEST_TEMPLATE,
}

_REQUEST_TEMPLATES_IT: dict[str, str] = {
    "msr_semiexperimental_refinement": MORPHEUS_MSR_REQUEST_TEMPLATE_IT,
    "semiexperimental_refinement": MORPHEUS_FULL_REQUEST_TEMPLATE_IT,
    "hybrid_anharmonic_spectroscopy": HYBRID_ANHARMONIC_REQUEST_TEMPLATE_IT,
    "ring_reconstruction": RING_RECONSTRUCTION_REQUEST_TEMPLATE_IT,
    "oniom_qmmm_optimization": ONIOM_QMMM_REQUEST_TEMPLATE_IT,
    "qm1_qm2_optimization": QM1_QM2_REQUEST_TEMPLATE_IT,
}


def end_to_end_workflow_catalog() -> tuple[tuple[str, str, str], ...]:
    """Return the canonical workflow key, title and user-facing description."""

    return tuple((item.key, item.title, item.description) for item in workflow_recipes())


def suggested_workflow_request(recipe_key: str, *, locale: str = "en") -> str:
    """Return an editable natural-language request for one canonical workflow."""

    normalized = recipe_key.strip()
    italian = str(locale).casefold().startswith("it")
    templates = _REQUEST_TEMPLATES_IT if italian else _REQUEST_TEMPLATES
    if normalized in templates:
        return templates[normalized]
    recipe = next((item for item in workflow_recipes() if item.key == normalized), None)
    if recipe is None:
        raise ValueError(f"unknown end-to-end workflow: {recipe_key}")
    if italian:
        return (
            f"Voglio eseguire il workflow MATRIX completo '{normalized}'.\n"
            "Obiettivo scientifico: [DESCRIVERE L'OBIETTIVO CHIMICO].\n"
            "Materiale iniziale: [PERCORSO ASSOLUTO, SMILES, DATASET O FONTE BIBLIOGRAFICA].\n"
            "Risultato richiesto: [DESCRIVERE IL RISULTATO].\n"
            "Validazione: [DESCRIVERE IL TEST DI ACCETTAZIONE].\n"
            "Chiedi conferma prima di ogni calcolo costoso o esclusione scientifica."
        )
    return (
        f"I want to run the end-to-end workflow '{recipe.title}'.\n"
        f"Scientific objective: {recipe.description}\n"
        "Starting material: [ABSOLUTE FILE PATH, SMILES, DATASET OR LITERATURE SOURCE].\n"
        "Required result: [DESCRIBE THE DELIVERABLE].\n"
        "Validation: [DESCRIBE THE ACCEPTANCE TEST].\n"
        "Ask for confirmation before any costly calculation or scientific exclusion."
    )


def _artifact_summary(path: Path, root: Path, *, schema: str = "") -> dict[str, object]:
    return {
        "path": str(path.relative_to(root)),
        "schema": schema,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }

GUIDED_PHASES: tuple[tuple[str, str], ...] = (
    ("question", "Define the chemical question and the decision the calculation must support."),
    ("molecular_state", "Import or construct the molecular system and freeze its identity."),
    ("representation", "Choose the chemically meaningful representation and active responses."),
    ("accuracy", "Select the accuracy ladder required by the target observable."),
    ("calculation", "Run the auditable calculation and preserve provenance and uncertainty."),
    ("validation", "Compare like with like against experiment or a frozen reference."),
    ("decision", "Interpret the residual, record the domain of validity and prepare the result."),
)

GUIDED_PHASES_IT: dict[str, str] = {
    "question": "Definire la domanda chimica e la decisione che il calcolo deve sostenere.",
    "molecular_state": "Importare o costruire il sistema molecolare e fissarne l'identità.",
    "representation": "Scegliere la rappresentazione chimicamente significativa e le risposte attive.",
    "accuracy": "Selezionare la gerarchia di accuratezza richiesta dall'osservabile.",
    "calculation": "Eseguire il calcolo verificabile conservando provenienza e incertezza.",
    "validation": "Confrontare quantità omogenee con l'esperimento o un riferimento fissato.",
    "decision": "Interpretare il residuo, registrare il dominio di validità e preparare il risultato.",
}


@dataclass(frozen=True)
class OneReply:
    text: str
    stage: str
    project_root: Path | None = None


@dataclass
class ProjectBrief:
    objective: str = ""
    desired_result: str = ""
    starting_point: str = ""
    validation: str = ""
    name: str = ""


@dataclass
class KeymakerSession:
    base_dir: Path
    locale: str = "en"
    brief: ProjectBrief = field(default_factory=ProjectBrief)
    stage: str = "objective"
    project_root: Path | None = None
    phase_index: int = 0
    transcript: list[dict[str, str]] = field(default_factory=list)
    workflow_plan: WorkflowPlan | None = None
    environment: MatrixEnvironment | None = None
    intent_compiler: IntentCompiler = field(default_factory=DeterministicIntentCompiler)
    language_compiler: GuardedLanguageIntentCompiler = field(
        default_factory=GuardedLanguageIntentCompiler
    )
    plan_assembler: DeterministicPlanAssembler = field(default_factory=DeterministicPlanAssembler)
    intent_compilation: IntentCompilation | None = None

    def __post_init__(self) -> None:
        self.locale = "it" if str(self.locale).casefold().startswith("it") else "en"
        self.base_dir = Path(self.base_dir).expanduser().resolve()
        if self.environment is None:
            config_path = Path(os.environ.get("MATRIX_CONFIG", "~/.config/matrix/environment.json")).expanduser()
            self.environment = (
                load_runtime_environment(config_path)
                if config_path.is_file()
                else default_environment(projects_root=self.base_dir)
            )
        self._record("assistant", self.opening_message)

    @classmethod
    def resume(
        cls,
        project_root: Path | str,
        *,
        locale: str = "en",
    ) -> "KeymakerSession":
        """Restore a persistent guided project without repeating its interview."""
        root = Path(project_root).expanduser().resolve()
        manifest_path = root / "matrix-project.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Keymaker project manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != KEYMAKER_SCHEMA:
            raise ValueError(f"unsupported Keymaker project schema: {manifest.get('schema')}")
        session = cls(root.parent, locale=locale)
        project = manifest.get("project", {})
        if not isinstance(project, dict):
            raise ValueError("invalid Keymaker project brief")
        session.brief = ProjectBrief(
            objective=str(project.get("objective", "")),
            desired_result=str(project.get("desired_result", "")),
            starting_point=str(project.get("starting_point", "")),
            validation=str(project.get("validation", "")),
            name=str(project.get("name", root.name)),
        )
        session.project_root = root
        session.intent_compilation = read_intent_compilation(root)
        session.workflow_plan = read_workflow_plan(root)
        environment_path = root / "state" / "matrix-environment.json"
        if environment_path.is_file():
            session.environment = MatrixEnvironment.from_dict(
                json.loads(environment_path.read_text(encoding="utf-8"))
            )
        transcript_path = root / "state" / "keymaker-conversation.jsonl"
        session.transcript = []
        if transcript_path.is_file():
            session.transcript = [
                json.loads(line)
                for line in transcript_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        current_phase = str(manifest.get("current_phase", GUIDED_PHASES[0][0]))
        session.phase_index = next(
            (
                index
                for index, (key, _description) in enumerate(GUIDED_PHASES)
                if key == current_phase
            ),
            0,
        )
        session.stage = (
            "complete" if manifest.get("status") == "ready-for-review" else "guide"
        )
        session._record("assistant", session._t(
            f"Resumed project {root.name}. The persisted workflow and decisions are loaded.",
            f"Progetto {root.name} ripreso. Il percorso e le decisioni salvate sono stati caricati.",
        ))
        session._persist_transcript()
        return session

    @property
    def opening_message(self) -> str:
        return self._t(
            (
                "Describe the complete calculation in chemical terms if you can; "
                "otherwise choose one of the available end-to-end workflows and I will suggest "
                "an editable request. I will ask only for missing information and turn the request "
                "into an auditable MATRIX project and will never authorize a calculation for you."
            ),
            (
                "Descriva il calcolo completo in termini chimici; "
                "in alternativa scelga uno dei percorsi disponibili e preparerò una richiesta "
                "modificabile. Chiederò soltanto le informazioni mancanti e trasformerò la "
                "richiesta in un progetto MATRIX verificabile, senza autorizzare calcoli al suo posto."
            ),
        )

    @property
    def prompt(self) -> str:
        prompts = (
            {
                "objective": "Cosa desidera prevedere, spiegare, identificare o progettare?",
                "desired_result": "Quale osservabile o decisione concreta deve produrre il progetto?",
                "starting_point": (
                    "Di cosa dispone già: struttura, SMILES, spettro, lista di candidati o dati?"
                ),
                "validation": "Come deve essere verificata o validata la previsione?",
                "intent_clarification": "Qual è il risultato scientifico prioritario?",
                "name": "Quale nome devo assegnare alla cartella del progetto?",
            }
            if self.locale == "it"
            else {
                "objective": "What do you want to predict, explain, identify or design?",
                "desired_result": "Which observable or concrete decision should the project deliver?",
                "starting_point": (
                    "What do you already have: a structure, SMILES, spectrum, candidate list or dataset?"
                ),
                "validation": "How should the prediction be tested or validated?",
                "intent_clarification": "Which scientific result is primary?",
                "name": "What name should I give the project folder?",
            }
        )
        if self.stage == "guide":
            key, description = GUIDED_PHASES[self.phase_index]
            if self.locale == "it":
                description = GUIDED_PHASES_IT[key]
                return (
                    f"Fase corrente — {key}: {description} "
                    "Cosa devo registrare prima di procedere?"
                )
            return f"Current phase — {key}: {description} What should I record before we proceed?"
        return prompts[self.stage]

    @property
    def suggested_name(self) -> str:
        words = self.brief.objective.lower().split()[:7]
        return slugify("-".join(words))[:64] or "matrix-project"

    def set_base_dir(self, value: Path | str) -> None:
        if self.project_root is not None:
            raise RuntimeError(self._t(
                "the project location is frozen after project creation",
                "la posizione del progetto non può cambiare dopo la sua creazione",
            ))
        self.base_dir = Path(value).expanduser().resolve()

    def answer(self, message: str) -> OneReply:
        value = str(message).strip()
        if not value:
            return OneReply(self._t(
                "Please give me a short answer so I can preserve the decision.",
                "Fornisca una breve risposta, così potrò registrare la decisione.",
            ), self.stage)
        self._record("user", value)

        if self.stage == "objective":
            one_shot = self.language_compiler.compile_text(value)
            if one_shot.ready:
                self.brief.objective = one_shot.request.objective
                self.brief.desired_result = one_shot.request.desired_result
                self.brief.starting_point = one_shot.request.starting_point
                self.brief.validation = one_shot.request.validation
                self.intent_compilation = one_shot
                suggestion = self.suggested_name
                return self._advance("name", self._t(
                    f"I resolved the request with confidence {one_shot.confidence:.2f}. "
                    f"{self._intent_summary(one_shot)} "
                    f"Suggested folder name: {suggestion}. Accept it or type another name.",
                    f"Ho interpretato la richiesta con confidenza {one_shot.confidence:.2f}. "
                    f"{self._intent_summary(one_shot)} "
                    f"Nome suggerito per la cartella: {suggestion}. "
                    "Lo accetti oppure indichi un altro nome.",
                ))
            adaptive = (
                one_shot.requirements.method
                or one_shot.requirements.backend != "auto"
                or one_shot.request.starting_point
            )
            simple_missing = {
                "desired_result", "starting_point", "validation"
            }
            if (
                adaptive
                and one_shot.missing_fields
                and set(one_shot.missing_fields) <= simple_missing
                and not any(issue.severity == "error" for issue in one_shot.issues)
            ):
                self.brief.objective = one_shot.request.objective or value
                self.brief.desired_result = one_shot.request.desired_result
                self.brief.starting_point = one_shot.request.starting_point
                self.brief.validation = one_shot.request.validation
                next_stage = next(
                    stage for stage in ("desired_result", "starting_point", "validation")
                    if stage in one_shot.missing_fields
                )
                return self._advance(next_stage, self.prompt_for(next_stage))
            self.brief.objective = value
            return self._advance("desired_result", self.prompt_for("desired_result"))
        if self.stage == "desired_result":
            self.brief.desired_result = value
            return self._advance("starting_point", self.prompt_for("starting_point"))
        if self.stage == "starting_point":
            self.brief.starting_point = value
            return self._advance("validation", self.prompt_for("validation"))
        if self.stage == "validation":
            self.brief.validation = value
            self.intent_compilation = self.intent_compiler.compile(self._intent_request())
            if not self.intent_compilation.ready:
                self.stage = "intent_clarification"
                reply = self._clarification(self.intent_compilation)
                self._record("assistant", reply)
                return OneReply(reply, self.stage, self.project_root)
            suggestion = self.suggested_name
            return self._advance("name", self._t(
                f"I can now create the project. {self._intent_summary(self.intent_compilation)} "
                f"Suggested folder name: {suggestion}. Accept it or type another name.",
                f"Posso ora creare il progetto. {self._intent_summary(self.intent_compilation)} "
                f"Nome suggerito per la cartella: {suggestion}. "
                "Lo accetti oppure indichi un altro nome.",
            ))
        if self.stage == "intent_clarification":
            self.brief.desired_result = "; ".join(
                item for item in (self.brief.desired_result, value) if item
            )
            self.intent_compilation = self.intent_compiler.compile(self._intent_request())
            if not self.intent_compilation.ready:
                reply = self._clarification(self.intent_compilation)
                self._record("assistant", reply)
                return OneReply(reply, self.stage, self.project_root)
            suggestion = self.suggested_name
            return self._advance("name", self._t(
                f"The workflow is now unambiguous. {self._intent_summary(self.intent_compilation)} "
                f"Suggested folder name: {suggestion}. Accept it or type another name.",
                f"Il percorso è ora univoco. {self._intent_summary(self.intent_compilation)} "
                f"Nome suggerito per la cartella: {suggestion}. "
                "Lo accetti oppure indichi un altro nome.",
            ))
        if self.stage == "name":
            requested = self.suggested_name if value.lower() in {"accept", "ok", "yes", "sì"} else value
            try:
                root = self._create_project(requested)
            except FileExistsError:
                reply = self._t(
                    f"The folder '{slugify(requested)}' already exists and is not empty. "
                    "Choose another project name; I will not overwrite it.",
                    f"La cartella '{slugify(requested)}' esiste già e non è vuota. "
                    "Scelga un altro nome; non sovrascriverò i dati esistenti.",
                )
                self._record("assistant", reply)
                return OneReply(reply, self.stage)
            self.stage = "guide"
            reply = self._t(
                f"Project created at {root}. I saved the brief, plan and complete conversation. "
                f"Recommended workflow: {self.workflow_plan.recipe_title}. {self.prompt}",
                f"Progetto creato in {root}. Ho salvato obiettivo, piano e conversazione completa. "
                f"Percorso raccomandato: {self.workflow_plan.recipe_title}. {self.prompt}",
            )
            self._record("assistant", reply)
            self._persist_transcript()
            return OneReply(reply, self.stage, root)

        if self.stage == "complete":
            reply = self._t(
                "This guided chain is already complete. Open the scientific workspace or start "
                "a new project if the chemical objective has changed.",
                "Questo percorso guidato è già completo. Apra l'ambiente scientifico oppure "
                "inizi un nuovo progetto se l'obiettivo chimico è cambiato.",
            )
            self._record("assistant", reply)
            self._persist_transcript()
            return OneReply(reply, self.stage, self.project_root)

        return self._guide(value)

    def prompt_for(self, stage: str) -> str:
        previous = self.stage
        self.stage = stage
        try:
            return self.prompt
        finally:
            self.stage = previous

    def _intent_summary(self, compilation: IntentCompilation) -> str:
        requirements = compilation.requirements
        parts = [f"workflow={compilation.selected_recipe}"]
        for label, value in (
            ("backend", requirements.backend),
            ("method", requirements.method),
            ("basis", requirements.basis),
            ("derivative", requirements.derivative),
            ("execution", requirements.execution),
        ):
            if value and value != "auto":
                parts.append(f"{label}={value}")
        if requirements.require_ecp:
            parts.append("ECP=required")
        prefix = "Interpretazione compilata: " if self.locale == "it" else "Compiled interpretation: "
        return prefix + ", ".join(parts) + "."

    def _clarification(self, compilation: IntentCompilation) -> str:
        if self.locale != "it":
            return compilation.clarification_questions[0]
        missing = ", ".join(compilation.missing_fields)
        suffix = f" Informazioni mancanti: {missing}." if missing else ""
        return f"La richiesta non identifica ancora un unico percorso scientifico.{suffix} Qual è il risultato prioritario?"

    def _t(self, english: str, italian: str) -> str:
        return italian if self.locale == "it" else english

    def _advance(self, stage: str, text: str) -> OneReply:
        self.stage = stage
        self._record("assistant", text)
        return OneReply(text, stage, self.project_root)

    def _guide(self, note: str) -> OneReply:
        assert self.project_root is not None
        self._append_phase_note(note)
        if self.phase_index < len(GUIDED_PHASES) - 1:
            self.phase_index += 1
            self._update_manifest()
            reply = self._t(f"Recorded. {self.prompt}", f"Registrato. {self.prompt}")
        else:
            self.stage = "complete"
            self._update_manifest(status="ready-for-review")
            reply = self._t(
                "The guided chain is complete. I have preserved every decision. "
                "Review the project plan and launch only the validated scientific actions.",
                "Il percorso guidato è completo. Ho conservato ogni decisione. "
                "Riveda il piano e avvii soltanto le azioni scientifiche validate.",
            )
        self._record("assistant", reply)
        self._persist_transcript()
        return OneReply(reply, self.stage, self.project_root)

    def _create_project(self, name: str) -> Path:
        slug = slugify(name)
        root = (self.base_dir / slug).resolve()
        if root.parent != self.base_dir:
            raise ValueError(self._t(
                "project name must resolve inside the selected project directory",
                "il nome del progetto deve rimanere nella cartella selezionata",
            ))
        compilation = self.intent_compilation or self.intent_compiler.compile(
            self._intent_request()
        )
        if not compilation.ready:
            raise ValueError(self._t(
                "the scientific intent must be resolved before project creation",
                "l'obiettivo scientifico deve essere definito prima di creare il progetto",
            ))
        self.intent_compilation = compilation
        self.workflow_plan = self.plan_assembler.build(compilation, project_id=slug)
        self.brief.name = name.strip() or slug
        with ProjectTransaction(root, preservation="retain") as transaction:
            staging = transaction.root
            ensure_workspace(staging)
            self.project_root = staging
            try:
                write_intent_compilation(compilation, staging)
                write_workflow_plan(self.workflow_plan, staging)
                assert self.environment is not None
                _write_json(
                    staging / "state" / "matrix-environment.json", self.environment.to_dict()
                )
                self._write_project_brief()
                self._write_plan()
                self._update_manifest(status="guided")
                ledger = ProvenanceLedger(staging, project_id=slug)
                ledger.append(
                    "project.created",
                    actor="keymaker",
                    subject_id=slug,
                    payload={
                        "project_manifest": _artifact_summary(
                            staging / "matrix-project.json", staging
                        )
                    },
                )
                for event_type, relative_path, schema in (
                    ("intent.compiled", "state/keymaker-intent.json", compilation.schema),
                    ("workflow.planned", "state/matrix-workflow.json", self.workflow_plan.schema),
                    (
                        "environment.recorded",
                        "state/matrix-environment.json",
                        self.environment.schema,
                    ),
                ):
                    ledger.append(
                        event_type,
                        actor="keymaker",
                        subject_id=slug,
                        payload={
                            "artifact": _artifact_summary(
                                staging / relative_path, staging, schema=schema
                            )
                        },
                    )
                transaction.commit()
            except Exception:
                self.project_root = None
                raise
        self.project_root = root
        return root

    def _manifest(self, *, status: str = "guided") -> dict[str, Any]:
        project_id = self.workflow_plan.project_id if self.workflow_plan is not None else ""
        return {
            "schema": KEYMAKER_SCHEMA,
            "project_id": project_id,
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "status": status,
            "preservation": {
                "project": "retain",
                "temporary_artifacts": "remove_on_close",
            },
            "lifecycle": PROJECT_LIFECYCLE_FILENAME,
            "reproducibility": {
                "intent": "state/keymaker-intent.json",
                "workflow": "state/matrix-workflow.json",
                "environment": "state/matrix-environment.json",
                "state_contract": "state/matrix-state.json",
            },
            "project": asdict(self.brief),
            "current_phase": GUIDED_PHASES[self.phase_index][0],
            "phases": [
                {"key": key, "description": description} for key, description in GUIDED_PHASES
            ],
            "conversation": "state/keymaker-conversation.jsonl",
            "intent": "state/keymaker-intent.json",
            "plan": "project-plan.md",
            "workflow": "state/matrix-workflow.json",
            "state_contract": "state/matrix-state.json",
            "workflow_recipe": self.workflow_plan.recipe_key if self.workflow_plan else "",
            "capability_profile": "state/matrix-environment.json",
            "provenance": f"state/{PROVENANCE_FILENAME}",
        }

    def _intent_request(self) -> IntentRequest:
        return IntentRequest(
            objective=self.brief.objective,
            desired_result=self.brief.desired_result,
            starting_point=self.brief.starting_point,
            validation=self.brief.validation,
        )

    def _update_manifest(self, *, status: str = "guided") -> None:
        assert self.project_root is not None
        path = self.project_root / "matrix-project.json"
        data = self._manifest(status=status)
        if path.is_file():
            previous = json.loads(path.read_text(encoding="utf-8"))
            data["created_utc"] = previous.get("created_utc", data["created_utc"])
        _write_json(path, data)
        if self.workflow_plan is not None:
            sync_state_contract(self.workflow_plan, self.project_root)

    def _write_project_brief(self) -> None:
        assert self.project_root is not None
        text = "\n".join(
            (
                f"# {self.brief.name}",
                "",
                "## Scientific objective",
                self.brief.objective,
                "",
                "## Required result",
                self.brief.desired_result,
                "",
                "## Starting point",
                self.brief.starting_point,
                "",
                "## Validation",
                self.brief.validation,
                "",
            )
        )
        (self.project_root / "project-brief.md").write_text(text, encoding="utf-8")

    def _write_plan(self) -> None:
        assert self.project_root is not None
        lines = ["# MATRIX guided project plan", ""]
        if self.workflow_plan is not None:
            lines.extend(("## Recommended scientific workflow", ""))
            lines.extend(workflow_plan_lines(self.workflow_plan))
            lines.extend(("", "## Decision and validation phases", ""))
        for index, (key, description) in enumerate(GUIDED_PHASES, 1):
            lines.extend((f"## {index}. {key.replace('_', ' ').title()}", description, ""))
        (self.project_root / "project-plan.md").write_text("\n".join(lines), encoding="utf-8")

    def _append_phase_note(self, note: str) -> None:
        assert self.project_root is not None
        key, _description = GUIDED_PHASES[self.phase_index]
        path = self.project_root / "state" / "phase-decisions.jsonl"
        record = {"timestamp_utc": _utc_now(), "phase": key, "note": note}
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _record(self, role: str, text: str) -> None:
        self.transcript.append({"timestamp_utc": _utc_now(), "role": role, "text": text})

    def _persist_transcript(self) -> None:
        if self.project_root is None:
            return
        path = self.project_root / "state" / "keymaker-conversation.jsonl"
        path.write_text(
            "".join(json.dumps(item, sort_keys=True) + "\n" for item in self.transcript),
            encoding="utf-8",
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_json_write(path, data)
