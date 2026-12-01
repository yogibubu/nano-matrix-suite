from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from matrix_link.scan import QMScanBackend, ScanPoint, _run_mrcc_scan_point
from matrix_mrcc import read_mrcc_energy, read_mrcc_point_result, write_mrcc_point_input


def _write_fortran_gradient(path: Path, values: tuple[float, ...]) -> None:
    records = []
    for offset in range(0, len(values), 3):
        payload = struct.pack("<3d", *values[offset : offset + 3])
        marker = struct.pack("<i", len(payload))
        records.append(marker + payload + marker)
        path.write_bytes(b"".join(records))


def test_mrcc_atomtype_basis_keeps_hydrogen_out_of_core_valence_basis(tmp_path):
    target = write_mrcc_point_input(
        tmp_path / "MINP",
        ("S", "H", "H"),
        ((0.0, 0.0, 0.0), (0.0, 1.3, 0.0), (0.0, -1.3, 0.0)),
        method="DF-MP2",
        basis="cc-pwCVTZ",
        basis_by_element={"S": "cc-pwCVTZ", "H": "cc-pVTZ"},
    )

    text = target.read_text(encoding="utf-8")
    assert "basis=atomtype" in text
    assert "S:cc-pwCVTZ" in text
    assert "H:cc-pVTZ" in text


def test_mrcc_point_parser_prefers_full_precision_grad_artifact(tmp_path):
    output = tmp_path / "MINP.out"
    output.write_text(
        """
 FINAL ENERGY: -74.123456789012345
 Cartesian gradient in original orientation [au]:
    1  O      0.1000000000     0.2000000000     0.3000000000
 Normal termination of mrcc.
""",
        encoding="utf-8",
    )
    exact = (
        0.1000000000123,
        0.2000000000456,
        0.3000000000789,
    )
    _write_fortran_gradient(tmp_path / "GRAD", exact)

    result = read_mrcc_point_result(output)

    assert result.gradient_hartree_per_bohr.tolist() == list(exact)
    assert result.gradient_frame == "standard_orientation"
    assert result.gradient_source == "GRAD"

    (tmp_path / "GRAD").unlink()
    fallback = read_mrcc_point_result(output)
    assert fallback.gradient_hartree_per_bohr.tolist() == [0.1, 0.2, 0.3]
    assert fallback.gradient_frame == "input_orientation"
    assert fallback.gradient_source == "output"


def test_mrcc_energy_parser_prefers_final_lno_energy_with_mp2_corrections(tmp_path):
    output = tmp_path / "MINP.out"
    output.write_text(
        """
 Total CCSD(T) energy [au]:                    -0.070592407587
 Total CCSD(T) energy [au]:                   -76.336649503410
 Total LNO-CCSD(T) energy with MP2 corrections [au]: -76.336933369066
 Normal termination of mrcc.
""",
        encoding="utf-8",
    )

    assert read_mrcc_energy(output, method="LNO-CCSD(T)") == -76.336933369066


def test_mrcc_energy_parser_reads_the_explicit_mp2_f12_total(tmp_path):
    output = tmp_path / "MINP.out"
    output.write_text(
        " MP2-F12 correlation energy [au]:          -0.321000000000\n"
        " MP2-F12 energy [au]:                    -76.401234567890\n",
        encoding="utf-8",
    )

    assert read_mrcc_energy(output, method="MP2-F12") == -76.401234567890


def test_link_mrcc_adapter_sets_resources_finds_sibling_and_rotates_gradient_once(
    tmp_path,
    monkeypatch,
    authorized_test_calculation_parent,
):
    del authorized_test_calculation_parent
    install = tmp_path / "portable mrcc installation"
    install.mkdir()
    launcher = install / "dmrcc"
    launcher.write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess\n"
        "raise SystemExit(subprocess.call(['mrcc-worker']))\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    worker = install / "mrcc-worker"
    worker.write_text(
        """#!/usr/bin/env python3
from pathlib import Path
import os
import struct

text = Path('MINP').read_text(encoding='utf-8')
if 'mem=2gb' not in text or 'mpitasks=2' not in text:
    print('Fatal error: missing MRCC resource keywords')
    raise SystemExit(7)
if os.environ.get('OMP_NUM_THREADS') != '3':
    print('Fatal error: missing MRCC thread limit')
    raise SystemExit(8)
Path('worker.invoked').write_text('yes\\n', encoding='utf-8')
values = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
with Path('GRAD').open('wb') as handle:
    for offset in range(0, len(values), 3):
        payload = struct.pack('<3d', *values[offset:offset + 3])
        marker = struct.pack('<i', len(payload))
        handle.write(marker + payload + marker)
print(' FINAL ENERGY: -74.987654321098765')
print(' Cartesian coordinates in standard orientation [bohr]')
print('    1 O   0.000000000000  0.000000000000  0.000000000000')
print('    2 H   0.000000000000  1.889726124566  0.000000000000')
print('    3 H  -1.889726124566  0.000000000000  0.000000000000')
print(' Normal termination of mrcc.')
""",
        encoding="utf-8",
    )
    worker.chmod(0o755)
    monkeypatch.setenv("MATRIX_MRCC_EXE", str(launcher))

    point_dir = tmp_path / "point"
    point = ScanPoint(
        0,
        0.0,
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
    )
    result = _run_mrcc_scan_point(
        QMScanBackend(
            "mrcc",
            method="HF",
            basis="STO-3G",
            route="mpitasks=2",
            processors=3,
            memory_gb=2,
        ),
        ("O", "H", "H"),
        point,
        point_dir,
    )

    assert result.energy_hartree == -74.987654321098765
    assert np.allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        np.asarray([[2.0, -1.0, 3.0], [5.0, -4.0, 6.0], [8.0, -7.0, 9.0]]),
        atol=1.0e-10,
    )
    assert (point_dir / "worker.invoked").read_text(encoding="utf-8") == "yes\n"
    assert "mem=2gb" in (point_dir / "MINP").read_text(encoding="utf-8")
    assert result.execution["derivative_transport"] == "mrcc_grad_fortran_unformatted"
    assert result.execution["derivative_transport_lossless_float64"] is True
    assert result.execution["mrcc_gradient_frame"] == "standard_orientation"
