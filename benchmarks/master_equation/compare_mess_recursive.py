"""Original MESS recursive downward normalization: matrix and rates."""

from pathlib import Path
import json, os, subprocess, sys
import numpy as np


def compare_recursion(
    kernel_factory=None, *, flags="down notruncation", report_name="mess_recursive", scope=None
):
    if (
        subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
        != "Mac Studio di Vincenzo"
    ):
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "packages/matrix-kinetics/src"))
    sys.path.insert(0, str(Path(__file__).parent))
    from compare_mess import ours, read_constants, rate_table, load_reference_matrix, digest
    from matrix_kinetics.master_equation import (
        equilibrium_population,
        BathCoupledEquation,
        canonicalize_mode_rates,
    )
    from matrix_kinetics.master_equation.collision_models import RecursiveDownExponentialOperator
    from threadpoolctl import threadpool_limits

    if kernel_factory is None:
        kernel_factory = RecursiveDownExponentialOperator
    previous = json.loads((root / "qualification/mess.json").read_text())
    constants = read_constants(root / "reference/MESS")
    executable = root / "reference/mess-portable-build/build/mess"
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    records = []
    with threadpool_limits(limits=1):
        for row in previous["rows"]:
            if row["states"] > 512:
                continue
            wells = row["wells"]
            n = row["states"] // wells
            t = row["temperature_K"]
            p = row["pressure_bar"]
            folder = (
                root / "qualification/mess_cases_canonical" / f"{wells}w_{n}e_{int(t)}K_{p:g}bar"
            )
            text = (
                (folder / "timed.inp")
                .read_text()
                .replace("Factor[1/cm] 200", "Factor[1/cm] 80")
                .replace("Model\n", "Model\n EnergyRelaxationFlags " + flags + "\n")
            )
            (folder / (report_name + ".inp")).write_text(
                "SaveKineticMatrix " + report_name + "_kinetic.dat\n" + text
            )
            with (folder / (report_name + ".console")).open("w") as stream:
                subprocess.run(
                    [str(executable), report_name + ".inp"],
                    cwd=folder,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=180,
                )
            base, _, T, frequency = ours(
                wells, n, t, p, row["energy_reference_cm"], row["energy_step_cm"], constants
            )
            model = BathCoupledEquation(
                base.chemical,
                [
                    (b.well, kernel_factory(b, T, 80, frequency, infeasible_policy="renormalize"))
                    for b in base.blocks
                ],
            )
            matrix = load_reference_matrix(folder / (report_name + "_kinetic.dat"), constants)
            weights = np.sqrt(equilibrium_population(model.blocks, T))
            error = 0
            for i in range(model.size):
                vector = np.zeros(model.size)
                vector[i] = weights[i]
                error = max(
                    error, float(max(abs(-(model.generator @ vector) / weights - matrix[:, i])))
                )
            relative = error / max(matrix.diagonal())
            reduction = model.chemical_modes()
            if not reduction.valid:
                raise RuntimeError(reduction.reason)
            thermal = t * constants["kelv"] / constants["incm"]
            normalized = canonicalize_mode_rates(
                reduction,
                model.blocks,
                T,
                np.log(np.array((1, 2)[:wells]) * thermal**2 / 100),
                energy_reference="common separated zero",
            )
            reference = rate_table(folder / (report_name + ".out"))
            differences = []
            for i, b in enumerate(model.blocks):
                values = {
                    other.well: normalized.rates_s1[j, i]
                    for j, other in enumerate(model.blocks)
                    if i != j
                }
                values.update(
                    {name: rates[i] for name, rates in normalized.product_rates_s1.items()}
                )
                values[b.well] = -normalized.rates_s1[i, i]
                for name, value in values.items():
                    ref = reference[b.well][name]
                    if max(abs(value), abs(ref)) > 1e-14:
                        differences.append(abs(value - ref) / max(abs(value), abs(ref)))
            difference = max(differences)
            if relative > 1e-9 or difference > 1e-4:
                raise AssertionError((folder.name, relative, difference))
            record = dict(
                wells=wells,
                states=model.size,
                temperature_K=t,
                pressure_bar=p,
                matrix_relative_difference=float(relative),
                rate_relative_difference=float(difference),
                native_input_sha256=digest(folder / (report_name + ".inp")),
            )
            records.append(record)
            print(json.dumps(record), flush=True)
    result = dict(
        rate_owner_sha256=digest(root / "packages/matrix-kinetics/src/matrix_kinetics/rates.py"),
        reference=previous["reference"],
        rows=records,
        source_sha256={
            p.name: digest(p)
            for p in (root / "packages/matrix-kinetics/src/matrix_kinetics/master_equation").glob(
                "*.py"
            )
        },
        scope=scope
        or "Explicit nontruncating renormalized downward exp(-dE/80), complete tails and identical legacy unit mapping; independent native MESS matrix and canonical rates.",
    )
    (root / ("qualification/" + report_name + ".json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    compare_recursion()
