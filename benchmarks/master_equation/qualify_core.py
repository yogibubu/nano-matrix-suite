"""Run the finite-grain core qualification on the verified Mac Studio only."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone


def main():
    computer_name = subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
    if computer_name != "Mac Studio di Vincenzo" or platform.machine() != "arm64":
        raise SystemExit("qualification requires the verified Mac Studio; do not run on the laptop")
    root = Path(__file__).resolve().parents[2]
    output = root / "qualification"
    output.mkdir(exist_ok=True)
    sources = sorted((root / "packages/matrix-kinetics/src/matrix_kinetics/master_equation").glob("*.py"))
    tests = [root / ("tests/"+name) for name in (
        "test_chemical_master_equation.py", "test_matrix_kinetics.py",
        "test_master_equation_baths_capture.py", "test_master_equation_workflow.py",
        "test_architect_capture_refit.py", "test_fragment_capture_tail.py",
        "test_master_equation_collision_models.py", "test_master_equation_dynamics.py", "test_master_equation_reductions.py",
        "test_master_equation_network_workflow.py", "test_master_equation_rate_fitting.py",
        "test_master_equation_inverse_laplace.py", "test_master_equation_precision.py",
        "test_master_equation_molecular_inputs.py", "test_master_equation_network_limits.py",
        "test_master_equation_grid_convergence.py", "test_master_equation_conformer_grouping.py",
        "test_master_equation_energy_dependent.py", "test_master_equation_rational_propagation.py")]
    sources.extend(root / ("packages/matrix-trinity/src/matrix_trinity/"+name)
                   for name in ("gvpt2_rates.py","radiative_cascade.py"))
    sources.extend(root / ("packages/matrix-trinity/src/matrix_trinity/"+name)
                   for name in ("transition_state.py",))
    sources.extend(root / ("packages/matrix-rovib/src/matrix_rovib/"+name)
                   for name in ("statistical_convolution.py",))
    sources.extend(root / ("packages/matrix-kinetics/src/matrix_kinetics/"+name)
                   for name in ("advanced_tunneling.py","rates.py"))
    sources.append(root / "packages/matrix-architect/src/matrix_architect/capture_refit.py")
    sources.extend(root / ("packages/matrix-zaff/src/matrix_zaff/"+name)
                   for name in ("fragment_capture_tail.py","polarization.py"))
    observed = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sources + tests + [Path(__file__).resolve()]}
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                       PYTHONPATH=os.pathsep.join(str(root / ("packages/"+package+"/src")) for package in (
                           "matrix-kinetics","matrix-rovib","matrix-trinity")))
    with (output / "pytest.log").open("w") as stream:
        result = subprocess.run([sys.executable, "-m", "pytest", *map(str, tests), "-q",
                                 f"--junitxml={output / 'pytest.xml'}"],
                                env=environment, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
    suites = ET.parse(output / "pytest.xml").getroot().findall(".//testsuite")
    # Import only after the explicitly transferred source takes precedence.
    sys.path.insert(0, str(root / "packages/matrix-kinetics/src"))
    import numpy as np
    import scipy
    import matrix_kinetics.master_equation as me
    a = me.StateMeasure("A", [50, 150, 250], [100]*3, np.log([2, 4, 8]),
                        "shared zero", ("SAM", "LAM", "rotation"))
    b = me.StateMeasure("B", a.energy_cm, a.width_cm, np.log([3, 5, 9]), a.reference, a.sectors)
    builder = me.MasterEquationBuilder([a, b], 300)
    builder.add_isomerization("A", "B", [0, 1, 2], [0, 1, 2], [1e-12, 2e-12, 3e-12])
    for well in ("A", "B"):
        builder.add_thermal_pairs(well, [0, 0, 1], [1, 2, 2], [2, 1, 3])
    diagnostics = builder.build().diagnostics()
    report = dict(
        schema="matrix.kinetics.master_equation.core_qualification.v1",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        host=dict(hostname=platform.node(), computer_name=computer_name,
                  architecture=platform.machine(), python=sys.version,
                  numpy=np.__version__, scipy=scipy.__version__),
        source_sha256=observed,
        tests={name: sum(int(s.attrib.get(name, 0)) for s in suites)
               for name in ("tests", "failures", "errors", "skipped")},
        pytest_exit_code=result.returncode,
        closed_multiwell_diagnostics=diagnostics,
        qualified=["finite-bin state-count contract and resident ROVIB adapter",
                   "CRP to microcanonical rates in cm-1 units",
                   "common-energy reversible multiwell flux",
                   "supplied energy/angular-momentum transfer kernels and additive bath contributions",
                   "open stationary branching and sparse population/product propagation",
                   "capture injection and absolute association from the same reverse flux",
                   "matrix-free complete-tail exponential-down collisions",
                   "separate E and J bath jumps with exact detailed balance",
                   "checked chemical eigenmode reduction",
                   "inverse-power capture limits and supplied resolved angular channel flux",
                   "ZAFF-prior radial refit retaining long-range asymptotes",
                   "count-preserving conformer grouping with a finite-time error bound",
                   "pressure/temperature requests with explicit physical qualification gates",
                   "shared driven dynamics, photon observables and exact TRINITY radiative handoff",
                   "matrix-free low-frequency elimination and first resolvent moment",
                   "named hot/microcanonical preparations and source-grain product distributions",
                   "general network CLI, condition checkpoints and native MPI condition scheduling",
                   "bounded Arrhenius/PLOG/Chebyshev interpolation and unit-aware mechanism exports",
                   "positive bin-integrated inverse Laplace reconstruction",
                   "extended precision from positive coefficients with independent Decimal references",
                   "actual Miller flux to shared LAM/rotational convolution handoff",
                   "multiwell zero-bath and complete-thermalization limits"],
        pending=["pressure-dependent OH + CH3OH molecular input completion and validation"],
        reference_comparison="see tumme.json: independent unmodified TUMME 2023 CSE component",
        scope="Core numerical qualification, not a molecular accuracy certification.",
    )
    (output / "core.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(tests=report["tests"], diagnostics=diagnostics,
                          report=str(output / "core.json")), indent=2))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
