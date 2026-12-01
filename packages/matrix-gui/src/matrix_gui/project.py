from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from matrix_core import WorkspaceLayout, ensure_workspace, tool_contract_readiness, xyzin_section_names

from .registry import MatrixToolWindowSpec, matrix_tool_window


@dataclass(frozen=True)
class MatrixProjectState:
    """Shared, headless project state consumed by the desktop shell and tool windows."""

    workspace: WorkspaceLayout
    xyzin: Path | None
    sections: tuple[str, ...]

    @property
    def title(self) -> str:
        return self.xyzin.stem if self.xyzin is not None else self.workspace.root.name

    def missing_sections(self, tool: MatrixToolWindowSpec | str) -> tuple[str, ...]:
        spec = tool if isinstance(tool, MatrixToolWindowSpec) else matrix_tool_window(tool)
        present = set(self.sections)
        return tuple(section for section in spec.required_sections if section not in present)

    def ready(self, tool: MatrixToolWindowSpec | str) -> bool:
        return not self.missing_sections(tool)

    def legacy_contract_ready(self, key: str) -> bool:
        if self.xyzin is None:
            return False
        return tool_contract_readiness(self.xyzin, key).ready


def open_matrix_project(
    xyzin: Path | str | None = None,
    *,
    workdir: Path | str | None = None,
) -> MatrixProjectState:
    target = Path(xyzin).expanduser().resolve() if xyzin is not None else None
    if target is not None and not target.is_file():
        raise FileNotFoundError(f"MATRIX xyzin project not found: {target}")
    if workdir is not None:
        root = Path(workdir).expanduser().resolve()
    elif target is not None:
        root = target.parent / f"{target.stem}.matrix"
    else:
        root = Path.cwd() / "matrix-project"
    workspace = ensure_workspace(root)
    sections = xyzin_section_names(target) if target is not None else ()
    return MatrixProjectState(workspace=workspace, xyzin=target, sections=sections)
