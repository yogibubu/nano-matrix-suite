"""Deterministic localisation and geometry audits for MATRIX Qt windows."""

from __future__ import annotations

from dataclasses import dataclass

try:
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import (
        QAbstractButton,
        QAbstractScrollArea,
        QApplication,
        QGroupBox,
        QLabel,
        QStackedWidget,
        QTabWidget,
        QWidget,
    )
except ModuleNotFoundError as exc:  # Headless MATRIX execution node.
    if exc.name is None or not exc.name.startswith("PySide6"):
        raise

    class _MissingQtType:
        pass

    QRect = QAbstractButton = QAbstractScrollArea = QApplication = _MissingQtType
    QGroupBox = QLabel = QStackedWidget = QTabWidget = QWidget = _MissingQtType
    _QT_AVAILABLE = False
else:
    _QT_AVAILABLE = True


SUPPORTED_UI_LOCALES = ("en", "it")

# Scientific names and acronyms intentionally remain invariant.  Keeping the
# catalogue explicit makes untranslated additions visible in review and lets a
# single window instance be switched repeatedly without losing its source text.
_ITALIAN: dict[str, str] = {
    "Kinetic model": "Modello cinetico",
    "Input request": "Richiesta di ingresso",
    "Output result": "Risultato",
    "Run BANE": "Esegui BANE",
    "Allow inexact equilibrium": "Consenti equilibrio non esatto",
    "Analyze and attach APOC contract": "Analizza e allega il contratto APOC",
    "Assemble overlapping fragments": "Assembla frammenti sovrapposti",
    "Automatic selection": "Selezione automatica",
    "Bonds": "Legami",
    "Browse": "Sfoglia",
    "Build / rebuild ESALC": "Costruisci / ricostruisci ESALC",
    "Build ESALC": "Costruisci ESALC",
    "Build vibrational spectrum": "Costruisci lo spettro vibrazionale",
    "Cancel": "Annulla",
    "Choose fragments…": "Scegli frammenti…",
    "Complete ORACLE report": "Completa il rapporto ORACLE",
    "Compute constants from geometry": "Calcola le costanti dalla geometria",
    "Final validation": "Validazione finale",
    "Fit ARCHITECT surface": "Adatta la superficie ARCHITECT",
    "Geometry optimizer": "Ottimizzatore geometrico",
    "Geometry…": "Geometria…",
    "Harmonic GF / scaling": "GF armonico / scalatura",
    "Import + perceive": "Importa e analizza",
    "Inspect / diagnostics": "Ispezione / diagnostica",
    "Local symmetry": "Simmetria locale",
    "Motions": "Movimenti",
    "Open / optimize in Avogadro": "Apri / ottimizza in Avogadro",
    "Overlap assembly": "Assemblaggio con sovrapposizione",
    "Primitive coordinates": "Coordinate primitive",
    "Project contract": "Contratto del progetto",
    "Reanalyse topology": "Rianalizza la topologia",
    "Refresh 2D": "Aggiorna 2D",
    "Refresh dashboard": "Aggiorna il pannello",
    "Regenerate ESALC motions": "Rigenera i movimenti ESALC",
    "Resume": "Riprendi",
    "Resume cached run": "Riprendi il calcolo salvato",
    "Rings": "Anelli",
    "Run LINK geometry optimization": "Esegui l’ottimizzazione geometrica LINK",
    "Run MORPHEUS fit": "Esegui l’adattamento MORPHEUS",
    "Run SENTINEL sampling cycle": "Esegui il ciclo di campionamento SENTINEL",
    "Save as": "Salva con nome",
    "Save as…": "Salva con nome…",
    "Save optimized XYZ as…": "Salva XYZ ottimizzato con nome…",
    "Save report…": "Salva rapporto…",
    "Scientific dashboard": "Pannello scientifico",
    "Shared library": "Libreria condivisa",
    "Simulate spectrum": "Simula lo spettro",
    "Strict quality gates": "Controlli di qualità rigorosi",
    "Structural improvement / ARCHITECT": "Miglioramento strutturale / ARCHITECT",
    "Surface fitting": "Adattamento della superficie",
    "Symmetrize": "Simmetrizza",
    "Synthons": "Sintoni",
    "Thermochemistry": "Termochimica",
    "VPT2 / VCI": "VPT2 / VCI",
    "Validate": "Valida",
    "Workers": "Processi",
    "Write Gaussian input": "Scrivi l’input Gaussian",
    "workers": "processi",
}


@dataclass(frozen=True)
class WindowAuditReport:
    locale: str
    visible_controls: int
    translated_controls: int
    clipped_controls: tuple[str, ...]
    overlapping_controls: tuple[str, ...]
    localisation_errors: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not (
            self.clipped_controls
            or self.overlapping_controls
            or self.localisation_errors
        )


def normalize_ui_locale(locale: str) -> str:
    normalized = str(locale).strip().lower().replace("_", "-").split("-", 1)[0]
    if normalized not in SUPPORTED_UI_LOCALES:
        raise ValueError(
            f"Unsupported MATRIX UI locale {locale!r}; expected one of "
            f"{', '.join(SUPPORTED_UI_LOCALES)}"
        )
    return normalized


def apply_window_locale(window: QWidget, locale: str) -> int:
    """Apply the shared English/Italian catalogue to a complete tool window."""

    _require_qt()
    normalized = normalize_ui_locale(locale)
    translated = 0
    window.setProperty("matrix_locale", normalized)
    title_source = window.property("matrix_source_window_title")
    if title_source is None:
        title_source = window.windowTitle()
        window.setProperty("matrix_source_window_title", title_source)
    window.setWindowTitle(_translate(str(title_source), normalized))

    for widget in window.findChildren(QWidget):
        if isinstance(widget, QGroupBox):
            source = widget.property("matrix_source_text")
            if source is None:
                source = widget.title()
                widget.setProperty("matrix_source_text", source)
            target = _translate(str(source), normalized)
            widget.setTitle(target)
            translated += int(normalized == "it" and target != source)
        elif isinstance(widget, (QAbstractButton, QLabel)):
            source = widget.property("matrix_source_text")
            if source is None:
                source = widget.text()
                widget.setProperty("matrix_source_text", source)
            target = _translate(str(source), normalized)
            widget.setText(target)
            translated += int(normalized == "it" and target != source)
        if isinstance(widget, QTabWidget):
            for index in range(widget.count()):
                page = widget.widget(index)
                source = page.property("matrix_source_tab_text")
                if source is None:
                    source = widget.tabText(index)
                    page.setProperty("matrix_source_tab_text", source)
                target = _translate(str(source), normalized)
                widget.setTabText(index, target)
                translated += int(normalized == "it" and target != source)
    return translated


def audit_window_layout(window: QWidget, locale: str) -> WindowAuditReport:
    """Audit localisation, clipping and sibling overlap after Qt layout."""

    _require_qt()
    normalized = normalize_ui_locale(locale)
    translated = apply_window_locale(window, normalized)
    if not window.isVisible():
        window.show()
    QApplication.processEvents()

    controls = [
        widget
        for widget in window.findChildren(QWidget)
        if widget.isVisible() and _is_audited_control(widget)
    ]
    localisation_errors: list[str] = []
    clipped: list[str] = []
    overlaps: list[str] = []

    for widget in controls:
        source = widget.property("matrix_source_text")
        if source is not None and _widget_text(widget) != _translate(str(source), normalized):
            localisation_errors.append(_widget_name(widget))
        parent = widget.parentWidget()
        if parent is not None and not _inside_scroll_viewport(widget):
            available = parent.contentsRect().adjusted(-1, -1, 1, 1)
            if not available.contains(widget.geometry()):
                clipped.append(_widget_name(widget))

    by_parent: dict[QWidget, list[QWidget]] = {}
    for widget in controls:
        parent = widget.parentWidget()
        if parent is not None:
            by_parent.setdefault(parent, []).append(widget)
    for siblings in by_parent.values():
        for index, first in enumerate(siblings):
            for second in siblings[index + 1 :]:
                if _meaningful_intersection(first.geometry(), second.geometry()):
                    overlaps.append(f"{_widget_name(first)} <> {_widget_name(second)}")

    return WindowAuditReport(
        locale=normalized,
        visible_controls=len(controls),
        translated_controls=translated,
        clipped_controls=tuple(sorted(set(clipped))),
        overlapping_controls=tuple(sorted(set(overlaps))),
        localisation_errors=tuple(sorted(set(localisation_errors))),
    )


def _translate(text: str, locale: str) -> str:
    if locale == "it":
        return _ITALIAN.get(text, text)
    return text


def _require_qt() -> None:
    if not _QT_AVAILABLE:
        raise RuntimeError(
            "Qt window localisation and layout audits require the matrix-gui[qt] runtime"
        )


def _is_audited_control(widget: QWidget) -> bool:
    if isinstance(widget, (QStackedWidget, QAbstractScrollArea)):
        return False
    if isinstance(widget, QAbstractButton):
        return bool(widget.text().strip())
    if isinstance(widget, QGroupBox):
        return bool(widget.title().strip())
    if isinstance(widget, QLabel):
        return bool(widget.text().strip())
    return False


def _inside_scroll_viewport(widget: QWidget) -> bool:
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent.parentWidget(), QAbstractScrollArea):
            return True
        parent = parent.parentWidget()
    return False


def _meaningful_intersection(first: QRect, second: QRect) -> bool:
    intersection = first.intersected(second)
    return intersection.width() > 1 and intersection.height() > 1


def _widget_name(widget: QWidget) -> str:
    text = _widget_text(widget).strip()
    return text or widget.objectName() or type(widget).__name__


def _widget_text(widget: QWidget) -> str:
    if isinstance(widget, QGroupBox):
        return widget.title()
    return widget.text() if hasattr(widget, "text") else ""
