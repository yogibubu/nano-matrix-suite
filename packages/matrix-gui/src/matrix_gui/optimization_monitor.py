"""Multi-backend live monitor for LINK geometry optimizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


def read_optimizer_trace(run_dir: Path | str) -> list[dict[str, Any]]:
    """Read complete JSONL records from a local LINK run directory."""

    root = Path(run_dir).expanduser()
    candidates = (root / "optimizer_trace.jsonl", root / "optimization" / "optimizer_trace.jsonl")
    trace = next((path for path in candidates if path.is_file()), None)
    if trace is None:
        return []
    records: list[dict[str, Any]] = []
    for line in trace.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and "iteration" in record:
            records.append(record)
    return records


class OptimizationTrendWidget(QWidget):
    """Small dependency-free plot of energy and maximum force versus iteration."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.records: list[dict[str, Any]] = []
        self.setMinimumHeight(220)

    def set_records(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.update()

    @staticmethod
    def _series(records: list[dict[str, Any]], key: str) -> list[float]:
        values: list[float] = []
        for record in records:
            value = record.get(key)
            if isinstance(value, (int, float)):
                values.append(float(value))
        return values

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#fbfcfd"))
        if not self.records:
            painter.setPen(QColor("#52636b"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Waiting for optimizer_trace.jsonl…")
            return
        margin = 34
        plot = self.rect().adjusted(margin, 18, -12, -24)
        energy = self._series(self.records, "energy_hartree")
        force = self._series(self.records, "gradient_inf_norm")
        if not energy or not force:
            return
        emin, emax = min(energy), max(energy)
        fmin, fmax = min(force), max(force)
        if emax == emin:
            emax += 1.0
        if fmax == fmin:
            fmax += 1.0
        painter.setPen(QPen(QColor("#d8e0e4"), 1))
        painter.drawRect(plot)
        painter.setPen(QColor("#52636b"))
        painter.drawText(4, plot.top() + 4, "E / Ha")
        painter.drawText(4, plot.bottom(), "|g|")

        def points(values: list[float], low: float, high: float):
            count = max(1, len(values) - 1)
            return [
                (
                    plot.left() + index * plot.width() / count,
                    plot.bottom() - (value - low) / (high - low) * plot.height(),
                )
                for index, value in enumerate(values)
            ]

        energy_points = points(energy, emin, emax)
        force_points = points(force, fmin, fmax)
        painter.setPen(QPen(QColor("#245b9b"), 2))
        for left, right in zip(energy_points, energy_points[1:]):
            painter.drawLine(left[0], left[1], right[0], right[1])
        painter.setPen(QPen(QColor("#b35c1e"), 2))
        for left, right in zip(force_points, force_points[1:]):
            painter.drawLine(left[0], left[1], right[0], right[1])
        painter.setPen(QColor("#245b9b"))
        painter.drawText(plot.right() - 86, plot.top() - 4, "energy")
        painter.setPen(QColor("#b35c1e"))
        painter.drawText(plot.right() - 38, plot.top() - 4, "|g|")


class OptimizationMonitorDialog(QDialog):
    """Live, backend-neutral optimization dashboard."""

    def __init__(
        self,
        run_dir: Path | str,
        *,
        settings: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.run_dir = Path(run_dir).expanduser()
        self.settings = dict(settings or {})
        self.setWindowTitle("Keymaker — optimization monitor")
        self.resize(900, 650)
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.trend = OptimizationTrendWidget()
        layout.addWidget(self.trend)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ("Iteration", "Energy / Ha", "Max |g|", "RMS |g|", "Trust", "QM evals", "Status")
        )
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table)
        self.parameters = QTextEdit()
        self.parameters.setReadOnly(True)
        self.parameters.setMaximumHeight(130)
        layout.addWidget(QLabel("Protocol parameters"))
        layout.addWidget(self.parameters)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def refresh(self) -> None:
        records = read_optimizer_trace(self.run_dir)
        self.trend.set_records(records)
        if records:
            last = records[-1]
            self.status.setText(
                f"{self.run_dir} · iteration {last.get('iteration', '—')} · "
                f"{last.get('message', last.get('status', ''))}"
            )
        else:
            self.status.setText(f"{self.run_dir} · waiting for optimizer trace")
        visible = records[-12:]
        self.table.setRowCount(len(visible))
        for row, record in enumerate(visible):
            values = (
                record.get("iteration", "—"),
                record.get("energy_hartree", "—"),
                record.get("gradient_inf_norm", "—"),
                record.get("gradient_rms_norm", "—"),
                record.get("trust_radius", "—"),
                record.get("qm_evaluations", "—"),
                record.get("status", "—"),
            )
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(str(value)))
        self.table.resizeColumnsToContents()
        self.parameters.setPlainText(json.dumps(self.settings, indent=2, sort_keys=True))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.timer.stop()
        super().closeEvent(event)
