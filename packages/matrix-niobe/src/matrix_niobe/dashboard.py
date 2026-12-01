"""Static local dashboard generation for NIOBE artifacts."""
from __future__ import annotations
import html, json
from pathlib import Path

def write_dashboard(reports: list[dict[str, object]], output: str | Path, *, title: str = "NIOBE dashboard") -> Path:
    target = Path(output); target.parent.mkdir(parents=True, exist_ok=True); sections = "".join(f"<article><h2>{html.escape(str(item.get('schema','report')))}</h2><pre>{html.escape(json.dumps(item, indent=2, sort_keys=True))}</pre></article>" for item in reports); target.write_text(f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><h1>{html.escape(title)}</h1>{sections}\n", encoding="utf-8"); return target
