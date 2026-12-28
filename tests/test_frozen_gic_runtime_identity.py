import matrix_smith.frozen_gic_realization as realization
import matrix_zaff.primitive_second_derivative as derivative_owner


def test_geometry_checkpoint_identity_depends_on_derivative_provider(monkeypatch):
    original = realization._geometry_runtime_identity()
    def alternate_provider(*args, **kwargs):
        return None
    monkeypatch.setattr(derivative_owner, 'analytic_primitive_second_derivative', alternate_provider)
    assert realization._geometry_runtime_identity() != original


def test_updated_analytic_source_invalidates_cached_chain_rules(tmp_path, monkeypatch):
    source = tmp_path/'analytic_provider.py'
    source.write_text('def provider():\n    return 1\n')
    namespace = {'__name__': 'temporary_analytic_provider'}
    exec(compile(source.read_text(), str(source), 'exec'), namespace)
    monkeypatch.setattr(derivative_owner, 'analytic_primitive_second_derivative', namespace['provider'])
    before = realization._geometry_runtime_identity()
    source.write_text('def provider():\n    return 2\n')
    assert realization._geometry_runtime_identity() != before
