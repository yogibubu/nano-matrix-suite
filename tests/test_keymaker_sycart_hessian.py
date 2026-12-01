from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from matrix_gui import keymaker_exploitation


def test_keymaker_routes_matrix_gfn2_hessian_through_sycart(
    tmp_path: Path, monkeypatch
) -> None:
    geometry = tmp_path / "optimized.xyzin"
    geometry.write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
    captured: list[str] = []

    def fake_run(arguments, *, cwd, check):
        captured.extend(str(value) for value in arguments)
        result = tmp_path / "final-hessian" / "sycart-hessian-gf.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(keymaker_exploitation, "matrix_command", lambda: ("matrix",))
    monkeypatch.setattr(keymaker_exploitation.subprocess, "run", fake_run)
    result = keymaker_exploitation._run_link_hessian(
        geometry,
        tmp_path,
        backend="matrix-gfn2",
        method="GFN2-xTB",
        basis="",
        charge=0,
        multiplicity=1,
        electronic_state=0,
        excited_states=None,
        state_spin="singlet",
        freeze_core=False,
        backend_threads=1,
        parallel_workers=2,
        memory_gb=2,
        displacement_basis="sycart",
        normal_mode_source=None,
        normal_mode_step=0.1,
        sycart_sign_symmetric=(1, 3),
    )
    assert result.name == "sycart-hessian-gf.json"
    assert captured[captured.index("--displacement-basis") + 1] == "sycart"
    indices = [
        captured[index + 1]
        for index, value in enumerate(captured)
        if value == "--sycart-sign-symmetric"
    ]
    assert indices == ["1", "3"]
