"""Run a qualified shared-state request; no electronic work is launched."""

import argparse
from .workflow import run_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument(
        "--mpi", action="store_true", help="distribute complete conditions across MPI ranks"
    )
    arguments = parser.parse_args()
    if arguments.mpi:
        from .distributed import run_mpi_file

        run_mpi_file(arguments.input, arguments.output)
    else:
        run_file(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
