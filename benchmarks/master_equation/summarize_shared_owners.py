"""Render the independent shared-owner evidence without numerical execution."""

from pathlib import Path
import hashlib, json


def main():
    root = Path(__file__).resolve().parents[2]
    folder = root / "docs/reports/chemical_master_equation_20261101"
    read = lambda name: json.loads((folder / name).read_text())
    mac = read("mac_studio_owners.json")
    oracle = read("oracle_owners.json")
    for report in (mac, oracle):
        assert report["exit_code"] == 0 and report["source_unchanged"]
        assert all(report["tests"][key] == 0 for key in ("failures", "errors", "skipped"))
        for relative, digest in report["source_sha256"].items():
            assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest, relative
    assert mac["source_sha256"] == oracle["source_sha256"]
    lines = [
        "Shared-owner integration and independent-host validation",
        "========================================================",
        "",
        "The molecular interfaces call the existing scientific owners. THERMO",
        "assembles contributions; GF/DVR supply regularized levels; SENTINEL",
        "runs the existing frozen WL kernel; ROVIB supplies convolution and",
        "canonical moments; KINETICS supplies one common RRKM/quantum-CRP rate",
        "kernel, VTST and Miller transmission;",
        "CORE supplies XYZIN section parsing, scientific identities and atomic IO.",
        "",
        "Oracle and Mac Studio execute separate complete test suites. No calculation",
        "is partitioned between these machines. Identical recorded source/test",
        "hashes match the local files.",
        "",
        ".. list-table:: Independent numerical and compatibility tests",
        "   :header-rows: 1",
        "",
        "   * - Host",
        "     - Tests",
        "     - Failures/errors/skips",
        "     - Threads per process",
    ]
    for r in (oracle, mac):
        lines += [
            "   * - " + r["host"],
            "     - " + str(r["tests"]["tests"]),
            "     - 0/0/0",
            "     - " + str(r["threads_per_process"]),
        ]
    lines += [
        "",
        "The tests include the complete shared XYZIN command, preservation of",
        "geometry and unrelated sections, unchanged legacy KINETICS operation,",
        "THERMO standard-state conversion, existing spectral and WL regressions,",
        "regularized DVR levels evaluated in the existing frozen WL kernel,",
        "one-coordinate canonical/microcanonical VTST, and selected precision",
        "modes through 512 states. Independent Decimal controls request 53/113/237",
        "bits with transfer/loss ratios through 10^60.",
        "",
        ".. list-table:: Native MESS density-weighted recursion",
        "   :header-rows: 1",
        "",
        "   * - Direction",
        "     - Cases",
        "     - Maximum matrix relative difference",
        "     - Maximum rate relative difference",
    ]
    for direction in ("down", "up"):
        r = read("mess_density_" + direction + ".json")
        assert (
            r["rate_owner_sha256"]
            == hashlib.sha256(
                (root / "packages/matrix-kinetics/src/matrix_kinetics/rates.py").read_bytes()
            ).hexdigest()
        )
        lines += [
            "   * - " + direction,
            "     - " + str(len(r["rows"])),
            "     - " + format(max(x["matrix_relative_difference"] for x in r["rows"]), ".4g"),
            "     - " + format(max(x["rate_relative_difference"] for x in r["rows"]), ".4g"),
        ]
    legacy = read("mess_recursive_reuse.json")
    assert (
        legacy["rate_owner_sha256"]
        == hashlib.sha256(
            (root / "packages/matrix-kinetics/src/matrix_kinetics/rates.py").read_bytes()
        ).hexdigest()
    )
    lines += [
        "",
        str(len(legacy["rows"]))
        + " ordinary recursive MESS cases also pass through the shared acceptance harness.",
        "",
    ]
    lines += [
        "",
        "Scope",
        "-----",
        "",
        "These tests establish numerical integration and reuse, not absolute",
        "molecular accuracy. The full OH + CH3OH pressure-dependent application",
        "requires its own completed molecular inputs. Orientation Monte Carlo,",
        "multifaceted VRC, external-format adapters and cross-machine execution",
        "are outside the current scope. The older core/reference performance",
        "reports preserve the preceding benchmark snapshot; this report records",
        "the shared-owner extensions.",
        "",
        "The detailed audit is docs/specifications/master_equation_shared_owners.rst.",
        "",
    ]
    (folder / "shared_owners.rst").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
