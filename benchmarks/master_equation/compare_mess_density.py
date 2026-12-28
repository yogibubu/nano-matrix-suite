"""Reuse the native recursive-convention acceptance harness for DOS weighting."""

from compare_mess_recursive import compare_recursion


def main():
    from matrix_kinetics.master_equation.density_collisions import (
        DensityWeightedExponentialOperator,
    )

    for direction in ("down", "up"):

        def kernel(block, temperature, alpha, frequency, *, infeasible_policy):
            return DensityWeightedExponentialOperator(
                block,
                temperature,
                alpha,
                frequency,
                direction=direction,
                infeasible_policy=infeasible_policy,
            )

        compare_recursion(
            kernel,
            flags="density " + direction + (" notruncation" if direction == "down" else ""),
            report_name="mess_density_" + direction,
            scope="Native MESS DOS-weighted "
            + direction
            + " proposal; complete tails, original DOS and legacy unit mapping.",
        )


if __name__ == "__main__":
    main()
