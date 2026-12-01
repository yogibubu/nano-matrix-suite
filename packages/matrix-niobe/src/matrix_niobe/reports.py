"""Small dependency-light HTML/PDF report renderers."""
from __future__ import annotations

import html
import json
from pathlib import Path
from collections.abc import Mapping, Sequence

def summarize_reports(reports: Sequence[Mapping[str, object]]) -> dict[str, object]:
    schemas: dict[str, int] = {}
    valid = 0
    for report in reports:
        schema = str(report.get("schema", "UNKNOWN")); schemas[schema] = schemas.get(schema, 0) + 1
        if report.get("valid", True): valid += 1
    return {"report_count": len(reports), "valid_count": valid, "invalid_count": len(reports) - valid, "schemas": dict(sorted(schemas.items()))}


def render_html_report(reports: Sequence[Mapping[str, object]], *, title: str = "NIOBE report") -> str:
    summary = summarize_reports(reports)
    body = "\n".join(f"<section><h2>{html.escape(str(r.get('schema', 'report')))}</h2><pre>{html.escape(json.dumps(r, indent=2, sort_keys=True))}</pre></section>" for r in reports)
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head><body><h1>{html.escape(title)}</h1><p>Reports: {summary['report_count']} | valid: {summary['valid_count']} | invalid: {summary['invalid_count']}</p><pre>{html.escape(json.dumps(summary['schemas'], indent=2, sort_keys=True))}</pre>{body}</body></html>\n"


def write_html_report(reports: Sequence[Mapping[str, object]], output: str | Path, *, title: str = "NIOBE report") -> Path:
    target = Path(output); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html_report(reports, title=title), encoding="utf-8")
    return target


def write_pdf_report(reports: Sequence[Mapping[str, object]], output: str | Path, *, title: str = "NIOBE report") -> Path:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError as exc:
        raise RuntimeError("install matrix-niobe[plot] to write PDF reports") from exc
    target = Path(output); target.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(target) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.text(0.05, 0.96, title, fontsize=16, va="top")
        fig.text(0.05, 0.92, json.dumps(list(reports), indent=2, sort_keys=True), family="monospace", fontsize=7, va="top")
        pdf.savefig(fig); plt.close(fig)
    return target
