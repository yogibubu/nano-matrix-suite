"""Reject mixed or stale source inputs before building a release."""
from tools.release.verify_source_snapshot import snapshot,verify


def test_source_snapshot_detects_changed_missing_and_extra_inputs(tmp_path):
    (tmp_path/'VERSION').write_text('0.1.0rc10\n')
    (tmp_path/'pyproject.toml').write_text('[project]\nname="probe"\nversion="0.1.0rc10"\n')
    source=tmp_path/'packages/probe/src/probe.py';source.parent.mkdir(parents=True);source.write_text('VALUE=1\n')
    expected=snapshot(tmp_path)
    assert verify(tmp_path,expected)['passed']
    source.write_text('VALUE=2\n')
    report=verify(tmp_path,expected)
    assert not report['passed'] and report['different']==['packages/probe/src/probe.py']
    source.unlink()
    added=source.with_name('added.py');added.write_text('VALUE=1\n')
    report=verify(tmp_path,expected)
    assert not report['passed']
    assert report['missing']==['packages/probe/src/probe.py']
    assert report['extra']==['packages/probe/src/added.py']


def test_build_tool_sources_are_bound_but_generated_builds_are_excluded(tmp_path):
    (tmp_path/'VERSION').write_text('0.1.0rc10\n')
    (tmp_path/'pyproject.toml').write_text('[project]\nname="probe"\n')
    builder=tmp_path/'tools/build/driver.py'
    builder.parent.mkdir(parents=True)
    builder.write_text('VALUE=1\n')
    generated=tmp_path/'packages/probe/build/temporary.c'
    generated.parent.mkdir(parents=True)
    generated.write_text('generated\n')
    expected=snapshot(tmp_path)
    assert 'tools/build/driver.py' in expected['files']
    assert 'packages/probe/build/temporary.c' not in expected['files']
    builder.write_text('VALUE=2\n')
    report=verify(tmp_path,expected)
    assert not report['passed']
    assert report['different']==['tools/build/driver.py']


def test_scientific_example_and_engine_sources_cannot_be_omitted(tmp_path):
    (tmp_path/'VERSION').write_text('0.1.0rc10\n')
    (tmp_path/'pyproject.toml').write_text('[project]\nname="probe"\n')
    helper=tmp_path/'examples/reference/helper.py'
    kernel=tmp_path/'engines/fortran/dvr/kernel.f'
    for path in (helper,kernel):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('reference source\n')
    expected=snapshot(tmp_path)
    helper.unlink()
    kernel.write_text('changed source\n')
    report=verify(tmp_path,expected)
    assert not report['passed']
    assert report['missing']==['examples/reference/helper.py']
    assert report['different']==['engines/fortran/dvr/kernel.f']
