"""Verify the authorized compute machines before numerical campaigns."""

from matrix_numerics.compute_hosts import verify_compute_host


def require_compute_host():
    """Return the host label used by SPARKS result records."""
    evidence = verify_compute_host()
    host = evidence["fqdn"].lower()
    if evidence["hardware_model"]:
        return f'{host} ({evidence["computer_name"]}; {evidence["hardware_model"]})'
    return host
