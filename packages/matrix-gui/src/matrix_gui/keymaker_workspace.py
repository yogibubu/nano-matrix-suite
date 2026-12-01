"""Persistent contextual workspace and GUI routing for KEYMAKER."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from typing import Any

from matrix_switch import parse_smiles, render_molecule_svg

from .molecule_commands import (
    MoleculeCommandResult,
    build_smiles_artifacts,
)
from .molecule_viewer import launch_avogadro
from .registry import matrix_tool_window, matrix_tool_windows


_MODULE_DESCRIPTIONS_IT = {
    "bane": "Cinetica di reazioni attivate (A), cattura senza barriera (B) e reti con master equation (N).",
    "oracle": "Percezione molecolare continua: simmetria, topologia, anelli, sintoni e miglioramento strutturale.",
    "apoc": "Cariche CM5, ordini di legame di Mayer e stato elettronico da risultati quantistici.",
    "fragments": "Pianificazione, stato elettronico e assemblaggio di frammenti molecolari sovrapposti.",
    "smith": "Costruzione e ispezione delle coordinate ESALC, SYCART ed esportazioni Gaussian.",
    "architect": "Costruzione, fitting e validazione dei campi di forza ZAFF.",
    "link": "CPCM sferico o ellissoidale, ottimizzazioni, punti di sella e valutazioni di energia, gradiente e Hessiano.",
    "sentinel": "Esplorazione riavviabile della superficie di energia potenziale.",
    "morpheus": "Raffinamento strutturale semisperimentale e modelli multi-struttura.",
    "trinity": "Spettroscopia armonica e anarmonica in coordinate ESALC.",
    "rotational_spectroscopy": "LOCK Studio: modelli rovibrazionali, simulazione, assegnazione, fit e diagnostica.",
    "vibrational_spectroscopy": "Spettri IR, Raman, VCD e ROA armonici, anarmonici e ibridi.",
    "thermochemistry_kinetics": "Termochimica, funzioni di partizione e conteggio degli stati.",
}


@dataclass(frozen=True)
class ContextAction:
    """One safe next action exposed by KEYMAKER."""

    key: str
    label_it: str
    label_en: str
    description_it: str
    description_en: str
    kind: str = "server"
    mode: str = ""

    def to_dict(self, locale: str) -> dict[str, str]:
        italian = locale.casefold().startswith("it")
        return {
            "key": self.key,
            "label": self.label_it if italian else self.label_en,
            "description": self.description_it if italian else self.description_en,
            "kind": self.kind,
            "mode": self.mode,
        }


class KeymakerWorkspace:
    """Keep the current scientific object alive across independent GUI actions."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.molecule: dict[str, Any] | None = None
        self.notice = ""

    def reset(self, root: Path | str | None = None) -> None:
        if root is not None:
            self.root = Path(root).expanduser().resolve()
        self.molecule = None
        self.notice = ""

    def consume(self, result: MoleculeCommandResult) -> None:
        context = result.context or {}
        if context.get("kind") != "molecule":
            return
        current = self.molecule or {}
        smiles = str(context.get("smiles") or current.get("smiles") or "").strip()
        if not smiles:
            return
        previous = current if current.get("smiles") == smiles else {}
        self.molecule = {
            **previous,
            **context,
            "smiles": smiles,
        }

    def snapshot(self, locale: str) -> dict[str, Any]:
        return {
            "molecule": dict(self.molecule) if self.molecule is not None else None,
            "notice": self.notice,
            "actions": [action.to_dict(locale) for action in self.actions()],
        }

    def actions(self) -> tuple[ContextAction, ...]:
        navigation = (
            ContextAction(
                "navigate.workflows",
                "Scegli una procedura",
                "Choose a workflow",
                "Apri le procedure MATRIX verificabili, incluse cavità CPCM, ottimizzazione e spettroscopia.",
                "Open auditable MATRIX workflows, including CPCM cavities, optimization and spectroscopy.",
                kind="mode",
                mode="workflow",
            ),
            ContextAction(
                "navigate.modules",
                "Apri un modulo MATRIX",
                "Open a MATRIX module",
                "Passa alla GUI specialistica più adatta.",
                "Move to the most appropriate specialist GUI.",
                kind="mode",
                mode="modules",
            ),
            ContextAction(
                "navigate.exploration",
                "Esplora la PES",
                "Explore the PES",
                "Configura GA, Monte Carlo o dinamica NVT/NPT, con parete sferica o ellissoidale e analisi CYPHER.",
                "Configure GA, Monte Carlo or NVT/NPT dynamics with spherical or ellipsoidal boundaries and CYPHER analysis.",
                kind="mode",
                mode="exploration",
            ),
        )
        if self.molecule is None:
            return (
                ContextAction(
                    "compose.name",
                    "Parti dal nome",
                    "Start from a name",
                    "Risolvi un nome d’uso in SMILES con SWITCH.",
                    "Resolve a common name into SMILES with SWITCH.",
                    kind="compose",
                ),
                ContextAction(
                    "compose.smiles",
                    "Parti da SMILES",
                    "Start from SMILES",
                    "Costruisci e visualizza direttamente una molecola.",
                    "Build and inspect a molecule directly.",
                    kind="compose",
                ),
                *navigation,
            )
        return (
            ContextAction(
                "molecule.depict2d",
                "Rappresentazione 2D",
                "2D depiction",
                "Mostra la rappresentazione interna di SWITCH.",
                "Show the internal SWITCH depiction.",
            ),
            ContextAction(
                "molecule.build3d",
                "Costruisci geometria 3D",
                "Build 3D geometry",
                "Genera e conserva un seed cartesiano deterministico.",
                "Generate and retain a deterministic Cartesian seed.",
            ),
            ContextAction(
                "molecule.avogadro",
                "Apri in Avogadro2",
                "Open in Avogadro2",
                "Visualizza o modifica la geometria corrente.",
                "Inspect or edit the current geometry.",
            ),
            ContextAction(
                "tool.oracle",
                "Continua in ORACLE",
                "Continue in ORACLE",
                "Apri percezione, simmetria, anelli, sintoni e frammentazione.",
                "Open perception, symmetry, rings, synthons and fragmentation.",
                kind="tool",
            ),
            ContextAction(
                "compose.name",
                "Cambia molecola",
                "Change molecule",
                "Risolvi un altro nome senza perdere il percorso corrente.",
                "Resolve another name without losing the current path.",
                kind="compose",
            ),
            *navigation,
        )

    def perform(self, action: str, *, locale: str) -> dict[str, Any]:
        italian = locale.casefold().startswith("it")
        if action == "molecule.depict2d":
            molecule = self._require_molecule()
            molecule["depiction_svg"] = render_molecule_svg(
                parse_smiles(str(molecule["smiles"])),
                explicit_hydrogens=False,
            )
            self.notice = (
                "Rappresentazione 2D generata internamente da SWITCH."
                if italian
                else "2D depiction generated internally by SWITCH."
            )
        elif action == "molecule.build3d":
            self._ensure_artifacts()
            self.notice = (
                f"Geometria 3D disponibile in {self.molecule['xyz_path']}."
                if italian
                else f"3D geometry available at {self.molecule['xyz_path']}."
            )
        elif action == "molecule.avogadro":
            self._ensure_artifacts()
            preview = launch_avogadro(
                str(self.molecule["xyz_path"]),
                self.root / "keymaker-viewer",
            )
            self.molecule["avogadro_path"] = str(preview)
            self.notice = (
                "Geometria aperta in Avogadro2."
                if italian
                else "Geometry opened in Avogadro2."
            )
        elif action.startswith("tool."):
            tool = action.partition(".")[2]
            self.launch_tool(tool)
            title = matrix_tool_window(tool).title
            self.notice = (
                f"GUI {title} aperta con il contesto corrente."
                if italian
                else f"{title} GUI opened with the current context."
            )
        else:
            raise ValueError(f"unknown KEYMAKER action: {action}")
        return self.snapshot(locale)

    def tool_catalog(self, locale: str) -> list[dict[str, Any]]:
        artifact = self._active_geometry()
        italian = locale.casefold().startswith("it")
        rows = []
        for spec in matrix_tool_windows():
            # The active artifact currently produced by SWITCH is a Cartesian
            # XYZ seed.  ORACLE can consume it directly; every other module
            # remains launchable but must request its own missing contract.
            ready = artifact is not None and spec.key == "oracle"
            rows.append(
                {
                    **spec.to_dict(),
                    "description": (
                        _MODULE_DESCRIPTIONS_IT.get(spec.key, spec.description)
                        if italian
                        else spec.description
                    ),
                    "ready": bool(ready),
                    "active_artifact": str(artifact) if artifact is not None else None,
                    "launch_action": f"tool.{spec.key}",
                }
            )
        return rows

    def launch_tool(self, key: str) -> None:
        spec = matrix_tool_window(key)
        command = [sys.executable, "-m", "matrix_gui", spec.key]
        artifact = self._active_geometry()
        if artifact is not None:
            command.append(str(artifact))
        command.extend(("--workdir", str(self.root / "keymaker-workspace")))
        subprocess.Popen(command)

    def _require_molecule(self) -> dict[str, Any]:
        if self.molecule is None:
            raise ValueError("no active molecule")
        return self.molecule

    def _ensure_artifacts(self) -> None:
        molecule = self._require_molecule()
        xyz = molecule.get("xyz_path")
        if xyz and Path(str(xyz)).is_file():
            return
        title = str(molecule.get("name", "")).strip()
        smi_path, xyz_path, svg_path = build_smiles_artifacts(
            str(molecule["smiles"]),
            workspace=self.root / "keymaker-molecules",
            title=title,
        )
        molecule.update(
            {
                "smi_path": str(smi_path),
                "xyz_path": str(xyz_path),
                "svg_path": str(svg_path),
                "depiction_svg": svg_path.read_text(encoding="utf-8"),
            }
        )

    def _active_geometry(self) -> Path | None:
        if self.molecule is None or not self.molecule.get("xyz_path"):
            return None
        path = Path(str(self.molecule["xyz_path"]))
        return path if path.is_file() else None


__all__ = ["ContextAction", "KeymakerWorkspace"]
