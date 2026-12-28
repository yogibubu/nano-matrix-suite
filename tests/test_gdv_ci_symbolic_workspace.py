"""Regress the oversized symbolic CI record and private-build isolation."""

import importlib.util
from pathlib import Path
from unittest.mock import patch as mock_patch

import pytest


SOURCE = Path(__file__).parents[1] / "examples/gdv_mcpdft/patch_ci_record_workspace.py"
SPEC = importlib.util.spec_from_file_location("ci_record_patch", SOURCE)
PATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PATCH)


@pytest.mark.parametrize("link", ["l510", "l1003"])
def test_all_symbolic_buffers_are_sized_and_other_workspaces_unchanged(link):
    decks = []
    for index, name in enumerate(sorted(PATCH.TARGETS[link])):
        prefix = "      " if index % 2 else "        "
        bound = "InToWP(10000)" if name == "stgam" else "10000"
        decks.append(
            f"*Deck {name}\n      Subroutine {name}\n"
            "      Implicit Real*8(A-H,O-Z)\n"
            f"{prefix}N2=N1+{bound}\n      End\n"
        )
    unrelated = (
        "*Deck FOP\n      Subroutine FOP\n"
        "      Implicit Real*8(A-H,O-Z)\n"
        "      N3=N2+10000\n      End\n"
    )
    changed, records = PATCH.patch("".join(decks) + unrelated, link)
    assert {row["routine"] for row in records} == PATCH.TARGETS[link]
    assert all(row["pointer_bounds"] == 1 for row in records)
    assert changed.count("Call MCMNRC(IF2800,NRec)") == len(records)
    assert unrelated in changed
    assert changed.count("*Deck MCMNRC") == 1
    with pytest.raises(ValueError, match="already present"):
        PATCH.patch(changed, link)


def test_incomplete_source_is_rejected():
    with pytest.raises(ValueError, match="required"):
        PATCH.patch("*Deck Other\n      End\n", "l510")


def test_private_build_never_links_mutable_archives_to_installed_files(tmp_path):
    source, output, installed = (tmp_path / name for name in ("source", "out", "native"))
    for path in (source, output, installed):
        path.mkdir()
    for name in ("l510.a", "l608.a", "l1003.a", "l608.F"):
        (installed / name).write_bytes(b"preserved native content")
        (source / name).symlink_to(installed / name)
    (source / "util.a").write_bytes(b"read-only dependency")
    (source / "l510.exe").write_bytes(b"old executable")
    (source / "l608.exe").write_bytes(b"old executable")
    (source / "l1003.exe").write_bytes(b"old executable")
    (source / "changed-l510").mkdir()
    PATCH.stage_build(source, output)
    for name in ("l510.a", "l608.a", "l1003.a", "l608.F"):
        assert not (output / name).is_symlink()
        (output / name).write_bytes(b"private replacement")
        assert (installed / name).read_bytes() == b"preserved native content"
    assert (output / "util.a").is_symlink()
    assert not (output / "changed-l510").exists()
    assert not (output / "l510.exe").exists()
    assert not (output / "l608.exe").exists()
    assert not (output / "l1003.exe").exists()


def test_staging_materializes_legacy_native_aliases(tmp_path):
    native, root = tmp_path / "native", tmp_path / "private"
    native.mkdir()
    build = root / "build"
    build.mkdir(parents=True)
    for link in ("l510", "l608", "l1003"):
        for suffix in (".F", ".a", ".exe"):
            name = link + suffix
            (native / name).write_bytes(b"installed content")
            (build / name).symlink_to(native / name)
    script = SOURCE.with_name("prepare_isolated_build.py").read_text()
    script = script.replace(
        "/home/enzo/gaussian_versions/gdv.j32/gdv", str(native)
    ).replace("/local/scratch/home/enzo/gdv-mcpdft-20261225", str(root))
    with mock_patch("socket.gethostname", return_value="oracle.sns.it"):
        exec(compile(script, "prepare_isolated_build.py", "exec"), {})
    for link in ("l510", "l608", "l1003"):
        for suffix in (".F", ".a"):
            target = build / (link + suffix)
            assert not target.is_symlink()
            target.write_bytes(b"private content")
            assert (native / target.name).read_bytes() == b"installed content"
        assert not (build / (link + ".exe")).exists()
