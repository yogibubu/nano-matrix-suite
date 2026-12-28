"""Independent ME/shared-owner qualification on Oracle OR Mac Studio only."""

from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, platform, socket, subprocess, sys
import xml.etree.ElementTree as ET


def main():
    if platform.system() == "Darwin":
        host = subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
        if host != "Mac Studio di Vincenzo":
            raise SystemExit("numerical qualification is forbidden on this Mac")
        label = "mac_studio"
        threads = "2"
    else:
        host = socket.getfqdn()
        if host != "oracle.sns.it":
            raise SystemExit("verified Oracle identity required")
        label = "oracle"
        threads = "1"
    root = Path(__file__).resolve().parents[2]
    output = root / "qualification"
    output.mkdir(exist_ok=True)
    packages = [
        "matrix-core",
        "matrix-cli",
        "matrix-kinetics",
        "matrix-thermo",
        "matrix-rovib",
        "matrix-trinity",
        "matrix-sentinel",
        "matrix-dvr",
        "matrix-gf",
    ]
    tests = sorted((root / "tests").glob("test_master_equation_*.py"))
    tests += [
        root / "tests" / name
        for name in [
            "test_chemical_master_equation.py",
            "test_matrix_kinetics.py",
            "test_architect_capture_refit.py",
            "test_fragment_capture_tail.py",
            "test_matrix_hdc_thermal_production.py",
            "test_matrix_rovib_thermo_contracts.py",
            "test_dvr_anchored_periodic_eg.py",
            "test_dvr_rational_periodic_eg.py",
        ]
    ]
    sources = list(
        (root / "packages/matrix-kinetics/src/matrix_kinetics/master_equation").glob("*.py")
    )
    sources += [
        root / path
        for path in [
            "packages/matrix-core/src/matrix_core/tool_contracts.py",
            "packages/matrix-cli/src/matrix_cli/parsers/spectroscopy.py",
            "packages/matrix-cli/src/matrix_cli/commands/spectroscopy.py",
            "packages/matrix-kinetics/src/matrix_kinetics/rates.py",
            "packages/matrix-thermo/src/matrix_thermo/pipeline.py",
            "packages/matrix-thermo/src/matrix_thermo/vibrational.py",
            "packages/matrix-rovib/src/matrix_rovib/statistical_convolution.py",
            "packages/matrix-sentinel/src/matrix_sentinel/quantum_rewl.py",
            "packages/matrix-sentinel/src/matrix_sentinel/_quantum_rewl_cpu.py",
            "packages/matrix-sentinel/src/matrix_sentinel/_quantum_wl_cpu.py",
            "packages/matrix-gf/src/matrix_gf/regularization.py",
            "packages/matrix-dvr/src/matrix_dvr/regularized_modes.py",
            "packages/matrix-dvr/src/matrix_dvr/msr.py",
            "packages/matrix-dvr/src/matrix_dvr/anchored_periodic_eg.py",
            "packages/matrix-dvr/src/matrix_dvr/rational_periodic_eg.py",
            "packages/matrix-dvr/src/matrix_dvr/contact_periodic_eg.py",
            "packages/matrix-architect/src/matrix_architect/capture_refit.py",
            "packages/matrix-zaff/src/matrix_zaff/radial.py",
            "packages/matrix-zaff/src/matrix_zaff/rigid_orbit_contact.py",
            "packages/matrix-trinity/src/matrix_trinity/hdc_statistical.py",
        ]
    ]

    def snapshot():
        return {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources + tests
        }

    before = snapshot()
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=os.pathsep.join(str(root / "packages" / p / "src") for p in packages),
        OMP_NUM_THREADS=threads,
        OPENBLAS_NUM_THREADS=threads,
        NUMBA_NUM_THREADS=threads,
    )
    with (output / (label + "_owners.log")).open("w") as stream:
        outcome = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                *map(str, tests),
                "-q",
                "--tb=short",
                "--junitxml=" + str(output / (label + "_owners.xml")),
            ],
            cwd=root,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
    suites = ET.parse(output / (label + "_owners.xml")).getroot().findall(".//testsuite")
    counts = {
        key: sum(int(s.attrib.get(key, 0)) for s in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }
    record = dict(
        host=host,
        architecture=platform.machine(),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version,
        threads_per_process=int(threads),
        independent_host_run=True,
        distributed_between_hosts=False,
        tests=counts,
        exit_code=outcome.returncode,
        source_sha256=before,
        source_unchanged=before == snapshot(),
    )
    (output / (label + "_owners.json")).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    return outcome.returncode or int(not record["source_unchanged"])


if __name__ == "__main__":
    raise SystemExit(main())
