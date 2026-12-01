"""Optional matplotlib-backed visualization adapters."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping


def plot_pca(report: Mapping[str, object], output: str | Path, *, x_component: int = 0,
             y_component: int = 1, title: str = "NIOBE PCA") -> dict[str, object]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("install matrix-niobe[plot] to use visualization") from exc
    coordinates = report.get("coordinates")
    if not isinstance(coordinates, list) or not coordinates:
        raise ValueError("PCA report has no coordinates")
    if x_component < 0 or y_component < 0:
        raise ValueError("component indices must be nonnegative")
    points = [[float(row[x_component]), float(row[y_component])] for row in coordinates]
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots()
    axis.scatter([p[0] for p in points], [p[1] for p in points])
    axis.set(xlabel=f"PC{x_component + 1}", ylabel=f"PC{y_component + 1}", title=title)
    fig.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return {"schema": "matrix.niobe.visualization.v1", "kind": "pca",
            "output": str(target), "x_component": x_component, "y_component": y_component}
