"""Export measured MPS qualification data and LaTeX rows to FAST_XTB."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if not report["accuracy_passed"] or not report["nve_passed"]:
        raise RuntimeError("qualification has not passed accuracy and NVE gates")
    args.destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.report, args.destination/args.report.name)
    compare_fresh = all("fresh_mps_median_seconds" in c for c in report["cases"])
    rows = []
    for c in report["cases"]:
        fresh = (f'{1000*c["fresh_mps_median_seconds"]:.2f} & '
                 if compare_fresh else "")
        rows.append(f'{c["atoms"]} & {c["orbitals"]} & '
                    f'{1000*c["cpu_median_seconds"]:.2f} & '
                    + fresh +
                    f'{1000*c["mps_median_seconds"]:.2f} & '
                    f'{c["speedup"]:.2f} \\\\')
    columns = "rrrrrr" if compare_fresh else "rrrrr"
    fresh_header = "Fresh/ms & " if compare_fresh else ""
    table = (f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n"
             "Atoms & AOs & CPU/ms & " + fresh_header +
             "MPS+CPU/ms & $t_{\\rm CPU}/t_{\\rm MPS+CPU}$ \\\\\n"
             "\\midrule\n" + "\n".join(rows)
             + "\n\\bottomrule\n\\end{tabular}\n")
    (args.destination/"timing_table.tex").write_text(table)
    print(json.dumps({
        "maximum_energy_error_hartree": report["maximum_energy_error_hartree"],
        "maximum_gradient_error_hartree_per_bohr": report["maximum_gradient_error_hartree_per_bohr"],
        "nve_excess_span_hartree": report["nve_excess_span_hartree"],
        "nve_half_step_excess_span_hartree": report["nve_half_step_excess_span_hartree"],
        "nve_spans_hartree": [[t["energy_span_hartree"] for t in report[key]] for key in ("nve", "nve_half_step")],
        "qualified_crossover_orbitals": report["qualified_crossover_orbitals"],
    }, indent=2))


if __name__ == "__main__":
    main()
