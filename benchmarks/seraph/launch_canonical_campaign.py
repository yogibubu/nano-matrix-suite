"""Launch canonical cases sequentially; each runner parallelizes seed blocks."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import subprocess
import argparse


ROOT = Path(__file__).resolve().parent
PYTHON = "/example/local-workspace/.venvs/matrix/bin/python3"
RUNNER = ROOT / "run_multiseed_ga.py"
_LOCAL_FRAGMENTS = ROOT / "rigid_fragments"
_MANUSCRIPT_FRAGMENTS = (
    Path("/example/local-workspace/Documents/git/manuscripts/SERAPH/references")
)
FRAGMENTS = (
    _LOCAL_FRAGMENTS
    if _LOCAL_FRAGMENTS.is_dir()
    else _MANUSCRIPT_FRAGMENTS
)
if not FRAGMENTS.is_dir():
    raise FileNotFoundError(
        "SERAPH rigid-fragment library not found in either "
        f"{_LOCAL_FRAGMENTS} or {_MANUSCRIPT_FRAGMENTS}"
    )
WATER = FRAGMENTS / "water_b3lyp_gd3bj_rigid.xyz"
CASES = (
    ("alpha_pinene", "alpha-pinene", 1, "gas-phase", FRAGMENTS / "alpha_pinene_rigid.xyz"),
    ("camphor", "camphor", 3, "gas-phase", FRAGMENTS / "camphor_b3lyp_gd3bj_rigid.xyz"),
    ("imidazole", "imidazole", 2, "gas-phase", FRAGMENTS / "imidazole_b3lyp_gd3bj_rigid.xyz"),
    ("uracil", "uracil", 4, "gas-phase", FRAGMENTS / "uracil_b3lyp_gd3bj_rigid.xyz"),
    ("thiouracil", "2-thiouracil", 4, "gas-phase", FRAGMENTS / "thiouracil_b3lyp_gd3bj_rigid.xyz"),
    ("uracil_solution", "uracil", 4, "first-shell-cpcm", FRAGMENTS / "uracil_b3lyp_gd3bj_rigid.xyz"),
    ("thiouracil_solution", "2-thiouracil", 4, "first-shell-cpcm", FRAGMENTS / "thiouracil_b3lyp_gd3bj_rigid.xyz"),
)


def run_case(item: tuple[str, str, int, str, Path], output_root: Path, incremental: bool) -> tuple[str, int]:
    label, case, count, profile, solute = item
    output = output_root / label
    if (output / "multiseed_manifest.json").is_file():
        return label, 0
    command = [
        PYTHON,
        str(RUNNER),
        "--output", str(output),
        "--case", case,
        "--max-solvent-count", str(count),
        "--profile", profile,
        "--solute-xyz", str(solute),
        "--solvent-xyz", str(WATER),
        "--hbond-sampling-policy", "atomic+pi",
    ]
    if not incremental:
        command.append("--fixed-composition")
    log = output.with_suffix(".launcher.log")
    output_root.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return label, completed.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the canonical SERAPH ZAFF-fast campaign")
    parser.add_argument("--incremental", action="store_true",
                        help="opt in to the incremental 1..N solvent-count scan")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    output_root = Path(
        args.output_root or os.environ.get(
            "SERAPH_CAMPAIGN_OUTPUT",
            str(ROOT / "canonical_multiseed_20260801_v11"),
        )
    ).expanduser().resolve()
    # A single active composition family prevents nested seed parallelism from
    # oversubscribing the host. Each runner still evaluates the initial three
    # seeds together and subsequent additions in pairs.
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = [pool.submit(run_case, item, output_root, args.incremental) for item in CASES]
        for future in as_completed(futures):
            label, returncode = future.result()
            print(f"{label}: returncode={returncode}", flush=True)


if __name__ == "__main__":
    main()
