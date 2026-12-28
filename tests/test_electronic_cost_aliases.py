"""A reused electronic job is charged once through all filesystem aliases."""
def test_job_costs_deduplicate_resolved_paths(tmp_path, monkeypatch):
    from complete_formamide_comparison import recorded_electronic_costs
    log = tmp_path/'output.log'
    log.write_text('Job cpu time: 0 days 0 hours 1 minutes 2.5 seconds\n'
                   'Elapsed time: 0 days 0 hours 0 minutes 9.0 seconds\n'
                   'Normal termination\n')
    alias = tmp_path/'reused.log'
    alias.symlink_to(log)
    monkeypatch.chdir(tmp_path)
    actual = recorded_electronic_costs(['output.log', log, alias])
    assert actual['jobs'] == 1
    assert actual['cpu_seconds'] == 62.5
    assert actual['summed_elapsed_seconds'] == 9.
