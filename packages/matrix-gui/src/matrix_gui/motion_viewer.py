"""Interactive Qt viewer shared by SMITH ESALC motions and normal modes."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PySide6.QtCore import QByteArray, QBuffer, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .owner_engines.motion_data import (
    MolecularMotion,
    MolecularMotionCollection,
    load_cartesian_normal_mode_collection,
    load_sonic_hessian_normal_mode_collection,
    load_sonic_motion_collection,
)


_ELEMENT_COLORS = {
    "H": QColor("#f4f4f4"),
    "C": QColor("#404850"),
    "N": QColor("#3050f8"),
    "O": QColor("#ff3030"),
    "F": QColor("#70d050"),
    "P": QColor("#ff8000"),
    "S": QColor("#e6c229"),
    "CL": QColor("#30c030"),
    "BR": QColor("#a62929"),
    "I": QColor("#8b4fb3"),
    "FE": QColor("#e06633"),
    "NI": QColor("#50a050"),
    "CU": QColor("#c88033"),
    "ZN": QColor("#8090b0"),
}


def render_sonic_style_png(
    atoms: tuple[str, ...] | list[str],
    coordinates_angstrom: np.ndarray,
    bonds: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    *,
    size: tuple[int, int] = (620, 440),
) -> bytes:
    """Render a static molecule with the same QPainter style as ESALC.

    This is deliberately the same camera and atom/bond drawing convention as
    :class:`MotionCanvas`; it is used for Keymaker previews so catalogue and
    polypeptide images no longer go through SWITCH's graph-only SVG layout.
    """

    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QApplication([])
    symbols = tuple(str(atom) for atom in atoms)
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if coordinates.shape != (len(symbols), 3) or not np.all(np.isfinite(coordinates)):
        raise ValueError("static ESALC rendering needs finite Cartesian coordinates")
    neighbours = {index: [] for index in range(len(symbols))}
    for left, right in bonds:
        if 0 <= left < len(symbols) and 0 <= right < len(symbols):
            neighbours[left].append(right)
            neighbours[right].append(left)
    visible = {
        index for index, symbol in enumerate(symbols)
        if symbol.upper() != "H"
        or any(symbols[parent].upper() in {"N", "O", "S"} for parent in neighbours[index])
    }
    if not visible:
        return b""
    centered = coordinates - np.mean(coordinates[list(visible)], axis=0)
    ry = 0.55
    rx = -0.35
    rotation_y = np.asarray(((np.cos(ry), 0.0, np.sin(ry)), (0.0, 1.0, 0.0), (-np.sin(ry), 0.0, np.cos(ry))))
    rotation_x = np.asarray(((1.0, 0.0, 0.0), (0.0, np.cos(rx), -np.sin(rx)), (0.0, np.sin(rx), np.cos(rx))))
    projected = (centered @ rotation_y.T @ rotation_x.T)[:, :2]
    width, height = size
    span = np.ptp(projected[list(visible)], axis=0)
    scale = min((width - 88.0) / max(float(span[0]), 1.0), (height - 88.0) / max(float(span[1]), 1.0), 42.0)
    projected *= scale
    projected[:, 0] += width / 2.0
    projected[:, 1] = height / 2.0 - projected[:, 1]

    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(QColor("#fbfcfe"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for left, right in bonds:
        if left not in visible or right not in visible:
            continue
        painter.setPen(QPen(QColor("#808891"), max(2.0, 0.075 * scale)))
        painter.drawLine(*_qpoints(projected[left], projected[right]))
    for index in sorted(visible, key=lambda item: centered[item, 2]):
        symbol = symbols[index]
        point = projected[index]
        radius = max(8.0, min(20.0, 0.18 * scale))
        color = _ELEMENT_COLORS.get(symbol.upper(), QColor("#d06adf"))
        painter.setPen(QPen(QColor("#30363c"), 1.0))
        painter.setBrush(color)
        painter.drawEllipse(point[0] - radius, point[1] - radius, 2.0 * radius, 2.0 * radius)
        if symbol.upper() != "C":
            painter.setPen(QColor("#111111") if color.lightness() > 130 else QColor("white"))
            painter.drawText(int(point[0] - radius), int(point[1] - radius), int(2 * radius), int(2 * radius), Qt.AlignmentFlag.AlignCenter, symbol)
    painter.end()
    output = QByteArray()
    buffer = QBuffer(output)
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    buffer.close()
    return bytes(output)


def _qpoints(left: np.ndarray, right: np.ndarray) -> tuple[QPointF, QPointF]:
    return QPointF(float(left[0]), float(left[1])), QPointF(float(right[0]), float(right[1]))


class MotionCanvas(QWidget):
    """Small dependency-free molecular canvas with rotation and animation."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(620, 440)
        self.setMouseTracking(True)
        self.collection: MolecularMotionCollection | None = None
        self.motion: MolecularMotion | None = None
        self.phase = 0.0
        self.amplitude = 0.15
        self.show_vectors = False
        self.rotation_x = -0.35
        self.rotation_y = 0.55
        self.zoom = 1.0
        self._last_mouse: QPoint | None = None

    def set_collection(self, collection: MolecularMotionCollection) -> None:
        self.collection = collection
        self.update()

    def set_motion(self, motion: MolecularMotion | None) -> None:
        self.motion = motion
        self.update()

    def coordinates(self) -> np.ndarray | None:
        if self.motion is None:
            return None
        reference = self.motion.reference_coordinates_angstrom
        if self.phase >= 0.0:
            delta = self._display_delta(self.motion.plus_coordinates_angstrom - reference)
            return reference + self.phase * delta
        delta = self._display_delta(self.motion.minus_coordinates_angstrom - reference)
        return reference + (-self.phase) * delta

    def _display_delta(self, delta: np.ndarray) -> np.ndarray:
        maximum = float(np.max(np.linalg.norm(delta, axis=1), initial=0.0))
        if maximum <= 1.0e-14:
            return np.zeros_like(delta)
        return np.asarray(delta, dtype=float) * (self.amplitude / maximum)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#fbfcfe"))
        coordinates = self.coordinates()
        if coordinates is None or self.collection is None:
            painter.setPen(QColor("#5b6570"))
            painter.drawText(self.rect(), Qt.AlignCenter, "No molecular motion selected")
            return
        projected, depth, scale = self._project(coordinates)
        ring_pairs: set[tuple[int, int]] = set()
        if len(self.motion.ring_atoms) >= 3:
            ring_pairs = {
                tuple(sorted((left, right)))
                for left, right in zip(
                    self.motion.ring_atoms,
                    self.motion.ring_atoms[1:] + self.motion.ring_atoms[:1],
                    strict=True,
                )
            }
        for left, right in self.collection.bonds:
            if 0 <= left < len(projected) and 0 <= right < len(projected):
                if tuple(sorted((left, right))) in ring_pairs:
                    painter.setPen(QPen(QColor("#e19a20"), max(4.0, 0.12 * scale)))
                else:
                    painter.setPen(QPen(QColor("#808891"), max(2.0, 0.075 * scale)))
                painter.drawLine(projected[left], projected[right])
        order = np.argsort(depth)
        for atom_index in order:
            symbol = self.collection.atoms[int(atom_index)]
            point = projected[int(atom_index)]
            radius = self._atom_radius(symbol, scale)
            color = _ELEMENT_COLORS.get(symbol.upper(), QColor("#d06adf"))
            if int(atom_index) in self.motion.highlighted_atoms:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(244, 177, 54, 90))
                halo = int(round(radius + 5.0))
                painter.drawEllipse(point, halo, halo)
            painter.setPen(QPen(QColor("#30363c"), 1.0))
            painter.setBrush(color)
            painter.drawEllipse(point, int(round(radius)), int(round(radius)))
            if radius >= 11.0 and symbol.upper() != "C":
                painter.setPen(QColor("#111111") if color.lightness() > 130 else QColor("white"))
                painter.drawText(
                    int(point.x() - radius),
                    int(point.y() - radius),
                    int(2 * radius),
                    int(2 * radius),
                    Qt.AlignCenter,
                    symbol,
                )
        if self.show_vectors:
            reference, _depth, _scale = self._project(
                self.motion.reference_coordinates_angstrom,
                fixed_scale=scale,
            )
            displaced, _depth, _scale = self._project(
                self.motion.reference_coordinates_angstrom
                + self._display_delta(
                    self.motion.plus_coordinates_angstrom
                    - self.motion.reference_coordinates_angstrom
                ),
                fixed_scale=scale,
            )
            for atom_index, (start, end) in enumerate(zip(reference, displaced, strict=True)):
                color = (
                    QColor("#e19a20")
                    if atom_index in self.motion.highlighted_atoms
                    else QColor("#d83838")
                )
                painter.setPen(
                    QPen(color, 2.8 if atom_index in self.motion.highlighted_atoms else 2.2)
                )
                painter.drawLine(start, end)
                self._draw_arrow_head(painter, start, end, color)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._last_mouse = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:
        if self._last_mouse is None or not (event.buttons() & Qt.LeftButton):
            return
        current = event.position().toPoint()
        delta = current - self._last_mouse
        self._last_mouse = current
        self.rotation_y += 0.01 * delta.x()
        self.rotation_x += 0.01 * delta.y()
        self.update()

    def mouseReleaseEvent(self, _event) -> None:
        self._last_mouse = None

    def wheelEvent(self, event) -> None:
        self.zoom = float(
            np.clip(self.zoom * (1.12 ** (event.angleDelta().y() / 120.0)), 0.25, 5.0)
        )
        self.update()

    def _project(
        self,
        coordinates: np.ndarray,
        *,
        fixed_scale: float | None = None,
    ) -> tuple[list, np.ndarray, float]:
        centered = np.asarray(coordinates, dtype=float) - np.mean(coordinates, axis=0)
        cx, sx = np.cos(self.rotation_x), np.sin(self.rotation_x)
        cy, sy = np.cos(self.rotation_y), np.sin(self.rotation_y)
        rotation_x = np.asarray(((1, 0, 0), (0, cx, -sx), (0, sx, cx)), dtype=float)
        rotation_y = np.asarray(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), dtype=float)
        rotated = centered @ (rotation_y @ rotation_x).T
        span = max(float(np.ptp(rotated[:, 0])), float(np.ptp(rotated[:, 1])), 1.0)
        scale = (
            fixed_scale
            if fixed_scale is not None
            else 0.72 * min(self.width(), self.height()) * self.zoom / span
        )
        points = [
            self.rect().center() + QPoint(int(scale * xyz[0]), int(-scale * xyz[1]))
            for xyz in rotated
        ]
        return points, rotated[:, 2], float(scale)

    @staticmethod
    def _atom_radius(symbol: str, scale: float) -> float:
        base = 0.13 if symbol.upper() == "H" else 0.18
        return float(np.clip(base * scale, 6.0, 23.0))

    @staticmethod
    def _draw_arrow_head(painter: QPainter, start, end, color: QColor) -> None:
        delta = end - start
        length = float(np.hypot(delta.x(), delta.y()))
        if length < 5.0:
            return
        unit = np.asarray((delta.x(), delta.y()), dtype=float) / length
        normal = np.asarray((-unit[1], unit[0]))
        tip = np.asarray((end.x(), end.y()), dtype=float)
        polygon = QPolygonF()
        for point in (tip, tip - 8.0 * unit + 3.5 * normal, tip - 8.0 * unit - 3.5 * normal):
            from PySide6.QtCore import QPointF

            polygon.append(QPointF(float(point[0]), float(point[1])))
        painter.setBrush(color)
        painter.drawPolygon(polygon)


class MotionViewerDialog(QDialog):
    def __init__(
        self,
        xyzin: Path | str,
        parent=None,
        *,
        initial_source: str = "sonic",
        initial_index: int = 0,
        sonic_hessian: Path | str | None = None,
    ) -> None:
        super().__init__(parent)
        self.xyzin = Path(xyzin).expanduser().resolve()
        self.collection: MolecularMotionCollection | None = None
        self._visible_motion_indices: list[int] = []
        self._phase_direction = 1
        self.setWindowTitle(f"MATRIX Motions — {self.xyzin.stem}")
        self.resize(900, 720)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.source_kind = QComboBox()
        self.source_kind.addItem("SMITH ESALC coordinates", "sonic")
        self.source_kind.addItem("Normal modes — Cartesian Hessian", "normal-cartesian")
        self.source_kind.addItem("Normal modes — ESALC Hessian file", "normal-sonic")
        form.addRow("Motion source", self.source_kind)
        self.hessian_row = QWidget()
        hessian_layout = QHBoxLayout(self.hessian_row)
        hessian_layout.setContentsMargins(0, 0, 0, 0)
        self.sonic_hessian = QLineEdit(str(sonic_hessian or ""))
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_hessian)
        hessian_layout.addWidget(self.sonic_hessian)
        hessian_layout.addWidget(browse)
        self.hessian_label = QLabel("ESALC Hessian")
        form.addRow(self.hessian_label, self.hessian_row)
        self.motion_choice = QComboBox()
        form.addRow("ESALC / normal mode", self.motion_choice)
        self.motion_search = QLineEdit()
        self.motion_search.setPlaceholderText("name, identifier or irrep")
        form.addRow("Search", self.motion_search)
        filter_row = QWidget()
        filter_layout = QHBoxLayout(filter_row)
        filter_layout.setContentsMargins(0, 0, 0, 0)
        self.family_filter = QComboBox()
        self.domain_filter = QComboBox()
        self.local_group_filter = QComboBox()
        self.symmetry_filter = QComboBox()
        self.symmetry_filter.addItem("All symmetry classes", "all")
        self.symmetry_filter.addItem("Globally total symmetric", "global-total")
        self.symmetry_filter.addItem("Locally total symmetric", "local-total")
        self.symmetry_filter.addItem("Global or local total", "either-total")
        self.symmetry_filter.addItem("Non-total / unclassified", "other")
        for widget in (
            self.family_filter,
            self.domain_filter,
            self.local_group_filter,
            self.symmetry_filter,
        ):
            filter_layout.addWidget(widget)
        form.addRow("Filters", filter_row)
        self.filter_count = QLabel()
        form.addRow("Visible", self.filter_count)
        layout.addLayout(form)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.canvas = MotionCanvas()
        layout.addWidget(self.canvas, stretch=1)
        controls = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.setChecked(False)
        self.play.toggled.connect(lambda playing: self.play.setText("Pause" if playing else "Play"))
        self.phase = QSlider(Qt.Horizontal)
        self.phase.setRange(-100, 100)
        self.phase.setValue(0)
        self.phase.valueChanged.connect(self._phase_changed)
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.01, 1.0)
        self.amplitude.setSingleStep(0.01)
        self.amplitude.setDecimals(2)
        self.amplitude.setSuffix(" Å")
        self.amplitude.setValue(0.15)
        self.amplitude.valueChanged.connect(self._amplitude_changed)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.1, 4.0)
        self.speed.setSingleStep(0.1)
        self.speed.setValue(1.0)
        self.vectors = QCheckBox("Cartesian vectors")
        self.vectors.toggled.connect(self._vectors_changed)
        save = QPushButton("Save current XYZ")
        save.clicked.connect(self._save_current_xyz)
        controls.addWidget(self.play)
        controls.addWidget(QLabel("Phase"))
        controls.addWidget(self.phase, stretch=1)
        controls.addWidget(QLabel("Max atom displacement"))
        controls.addWidget(self.amplitude)
        controls.addWidget(QLabel("Speed"))
        controls.addWidget(self.speed)
        controls.addWidget(self.vectors)
        controls.addWidget(save)
        layout.addLayout(controls)
        hint = QLabel(
            "Drag to rotate · mouse wheel to zoom · arrows show the normalized + motion · "
            "gold marks the defining atoms and ordered ring"
        )
        hint.setAlignment(Qt.AlignCenter)
        layout.addWidget(hint)
        self.source_kind.currentIndexChanged.connect(self._source_changed)
        self.motion_choice.currentIndexChanged.connect(self._motion_changed)
        self.motion_search.textChanged.connect(self._apply_filters)
        self.family_filter.currentIndexChanged.connect(self._apply_filters)
        self.domain_filter.currentIndexChanged.connect(self._apply_filters)
        self.local_group_filter.currentIndexChanged.connect(self._apply_filters)
        self.symmetry_filter.currentIndexChanged.connect(self._apply_filters)
        wanted = self.source_kind.findData(initial_source)
        self.source_kind.setCurrentIndex(max(wanted, 0))
        self._source_changed()
        if self.motion_choice.count():
            self.motion_choice.setCurrentIndex(
                min(max(initial_index, 0), self.motion_choice.count() - 1)
            )
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animate)
        self.timer.start(35)

    def _source_changed(self) -> None:
        kind = str(self.source_kind.currentData())
        self.hessian_row.setVisible(kind == "normal-sonic")
        self.hessian_label.setVisible(kind == "normal-sonic")
        try:
            if kind == "sonic":
                collection = load_sonic_motion_collection(self.xyzin)
            elif kind == "normal-cartesian":
                collection = load_cartesian_normal_mode_collection(self.xyzin)
            else:
                if not self.sonic_hessian.text().strip():
                    self._set_error("Select a ESALC Hessian file (.json, .npy or text matrix).")
                    return
                collection = load_sonic_hessian_normal_mode_collection(
                    self.xyzin,
                    self.sonic_hessian.text(),
                )
        except Exception as exc:
            self._set_error(str(exc))
            return
        self.collection = collection
        self.canvas.set_collection(collection)
        self._populate_filter_choices(collection)
        self._apply_filters()

    def _populate_filter_choices(self, collection: MolecularMotionCollection) -> None:
        choices = (
            (self.family_filter, "All families", sorted({m.family for m in collection.motions if m.family})),
            (self.domain_filter, "All local domains", sorted({m.local_domain for m in collection.motions if m.local_domain})),
            (self.local_group_filter, "All local groups", sorted({m.local_group for m in collection.motions if m.local_group})),
        )
        for combo, all_label, values in choices:
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(all_label, "")
            for value in values:
                combo.addItem(value, value)
            combo.blockSignals(False)
        self.symmetry_filter.blockSignals(True)
        self.symmetry_filter.setCurrentIndex(0)
        self.symmetry_filter.blockSignals(False)
        self.motion_search.blockSignals(True)
        self.motion_search.clear()
        self.motion_search.blockSignals(False)

    def _apply_filters(self) -> None:
        if self.collection is None:
            return
        previous_identifier = self.motion_choice.currentData()
        query = self.motion_search.text().strip().casefold()
        family = str(self.family_filter.currentData() or "")
        domain = str(self.domain_filter.currentData() or "")
        local_group = str(self.local_group_filter.currentData() or "")
        symmetry = str(self.symmetry_filter.currentData() or "all")
        visible: list[int] = []
        for index, motion in enumerate(self.collection.motions):
            searchable = " ".join(
                (motion.identifier, motion.label, motion.family, motion.irrep, motion.local_irrep)
            ).casefold()
            if query and query not in searchable:
                continue
            if family and motion.family != family:
                continue
            if domain and motion.local_domain != domain:
                continue
            if local_group and motion.local_group != local_group:
                continue
            is_global = motion.globally_totally_symmetric
            is_local = motion.locally_totally_symmetric
            if symmetry == "global-total" and not is_global:
                continue
            if symmetry == "local-total" and not is_local:
                continue
            if symmetry == "either-total" and not (is_global or is_local):
                continue
            if symmetry == "other" and (is_global or is_local):
                continue
            visible.append(index)
        self._visible_motion_indices = visible
        self.motion_choice.blockSignals(True)
        self.motion_choice.clear()
        selected = 0
        for position, index in enumerate(visible):
            motion = self.collection.motions[index]
            self.motion_choice.addItem(motion.label, motion.identifier)
            if motion.identifier == previous_identifier:
                selected = position
        if visible:
            self.motion_choice.setCurrentIndex(selected)
        self.motion_choice.blockSignals(False)
        self.motion_choice.setEnabled(bool(visible))
        self.filter_count.setText(f"{len(visible)} / {len(self.collection.motions)}")
        self._motion_changed()

    def _motion_changed(self) -> None:
        if self.collection is None or self.motion_choice.currentIndex() < 0:
            self.canvas.set_motion(None)
            return
        visible_index = self.motion_choice.currentIndex()
        if visible_index >= len(self._visible_motion_indices):
            self.canvas.set_motion(None)
            return
        motion = self.collection.motions[self._visible_motion_indices[visible_index]]
        self.canvas.set_motion(motion)
        self.detail.setText(f"{motion.detail}\nSource: {self.collection.source}")
        if motion.conditioning_status == "ILL_CONDITIONED":
            self.detail.setStyleSheet("color: #a32626; font-weight: 600;")
        elif motion.conditioning_status == "MODERATE":
            self.detail.setStyleSheet("color: #8a5a00;")
        else:
            self.detail.setStyleSheet("")

    def _set_error(self, message: str) -> None:
        self.collection = None
        self._visible_motion_indices = []
        self.motion_choice.clear()
        self.filter_count.clear()
        self.canvas.set_motion(None)
        self.detail.setText(message)
        self.detail.setStyleSheet("color: #a32626;")

    def _browse_hessian(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open frozen-ESALC Hessian",
            self.sonic_hessian.text() or str(self.xyzin.parent),
            "Hessian files (*.json *.npy *.txt *.dat);;All files (*)",
        )
        if path:
            self.sonic_hessian.setText(path)
            self._source_changed()

    def _phase_changed(self, value: int) -> None:
        self.canvas.phase = float(value) / 100.0
        self.canvas.update()

    def _amplitude_changed(self, value: float) -> None:
        self.canvas.amplitude = float(value)
        self.canvas.update()

    def _vectors_changed(self, checked: bool) -> None:
        self.canvas.show_vectors = bool(checked)
        self.canvas.update()

    def _animate(self) -> None:
        if not self.play.isChecked():
            return
        increment = max(1, int(round(3 * self.speed.value())))
        value = self.phase.value() + self._phase_direction * increment
        if value >= 100:
            value = 100
            self._phase_direction = -1
        elif value <= -100:
            value = -100
            self._phase_direction = 1
        self.phase.setValue(value)

    def _save_current_xyz(self) -> None:
        coordinates = self.canvas.coordinates()
        if coordinates is None or self.collection is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save displayed geometry",
            str(self.xyzin.with_name(f"{self.xyzin.stem}.motion.xyz")),
            "XYZ geometry (*.xyz)",
        )
        if not path:
            return
        lines = [str(len(self.collection.atoms)), self.detail.text().splitlines()[0]]
        lines.extend(
            f"{atom:2s} {x:16.10f} {y:16.10f} {z:16.10f}"
            for atom, (x, y, z) in zip(self.collection.atoms, coordinates, strict=True)
        )
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def launch_motion_viewer(
    xyzin: Path | str,
    *,
    source: str = "sonic",
    sonic_hessian: Path | str | None = None,
) -> int:
    """Launch the standalone viewer used by ``matrix smith view``."""
    owns_application = QApplication.instance() is None
    application = QApplication.instance() or QApplication(sys.argv[:1])
    dialog = MotionViewerDialog(
        xyzin,
        initial_source=source,
        sonic_hessian=sonic_hessian,
    )
    dialog.show()
    if owns_application:
        return int(application.exec())
    dialog.raise_()
    return 0
