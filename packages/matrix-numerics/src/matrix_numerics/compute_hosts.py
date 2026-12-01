"""Deployment-local compute-host verification for numerical campaigns."""

import os
import platform
import socket
import subprocess


_STUDIO_MODELS = frozenset({"Mac13,1", "Mac13,2", "Mac14,13", "Mac14,14", "Mac15,14", "Mac16,9"})


def configured_oracle_matches(host: str) -> bool:
    expected = os.environ.get("MATRIX_ORACLE_COMPUTE_HOST", "").strip()
    return bool(expected) and host.rstrip(".").casefold() == expected.rstrip(".").casefold()


def configured_studio_matches(host: str) -> bool:
    expected = os.environ.get("MATRIX_MAC_STUDIO_COMPUTE_HOST", "").strip()
    return bool(expected) and host.rstrip(".").casefold() == expected.rstrip(".").casefold()


def verify_compute_host() -> dict[str, str]:
    """Return real host evidence after verifying an allowed compute machine."""
    host = socket.getfqdn()
    system = platform.system()
    if system == "Linux" and configured_oracle_matches(host):
        return {"fqdn": host, "computer_name": "", "hardware_model": ""}
    if system == "Darwin":
        name = subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
        model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
        if "mac studio" in name.casefold() and model in _STUDIO_MODELS:
            return {"fqdn": host, "computer_name": name, "hardware_model": model}
    raise RuntimeError("An authorized Oracle or Mac Studio compute host is required")
