from types import SimpleNamespace

from tools.release.qualify_remote_wheelhouses import _remote_script


def test_remote_qualification_builds_from_verified_tag_worktree() -> None:
    machine = SimpleNamespace(
        name="ORACLE",
        remote_root="~/nano-MATRIX-current",
        runtime_venv="~/.venvs/matrix",
    )

    script = _remote_script(machine, "release-v7", "a" * 40)

    assert 'source="$base/source"' in script
    assert 'worktree add --detach "$source" release-v7' in script
    assert 'git -C "$source" verify-tag release-v7' in script
    assert 'git -C "$source" rev-parse HEAD' in script
    assert 'cd "$source"' in script
