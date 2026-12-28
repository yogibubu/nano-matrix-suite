"""Avoid replaying unchanged complete columns during partial acquisition."""
import hashlib


def source_fingerprint(output):
    digest = hashlib.sha256()
    paths = sorted(output.glob('source_*.npz'))
    for path in paths:
        if '.pending' in path.name:
            continue
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def requires_full_replay(report, verification, sources_unchanged):
    """Defer only when the independently verified cascade is unchanged.

    The caller checks all fixed molecular/code hashes each stage and compares
    the complete source-file fingerprint with the last full verification.
    New bare moments cannot change an already complete downward column.
    Every new complete column, final result, or mismatch requires full replay.
    """
    return not (
        sources_unchanged
        and verification.get('verified') is True
        and report.get('status', '').endswith('partial-source')
        and report.get('identity') == verification.get('identity')
        and report.get('starting_sources') == report.get('final_sources')
        == verification.get('verified_sources')
        and report.get('summary') == verification.get('summary')
    )
