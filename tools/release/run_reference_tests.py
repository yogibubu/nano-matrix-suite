"""Run the complete local suite in isolated pytest processes and retain evidence."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--test-files-from", type=Path,
                        help="Diagnostic rerun of an explicit JSON list of test modules")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = []
    if args.test_files_from is not None:
        selected = json.loads(args.test_files_from.read_text())
        if not isinstance(selected, list) or not selected:
            parser.error("test module list must be a nonempty JSON list")
        for name in selected:
            if not isinstance(name, str):
                parser.error("test module paths must be strings")
            path = Path(name)
            if (path.is_absolute() or not path.parts or '..' in path.parts or path.parts[0] != 'tests'
                    or path.suffix != '.py' or not (ROOT/path).is_file()):
                parser.error(f"not a repository test module: {name}")
        selected = sorted(set(selected))
    collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", *selected],
        cwd=ROOT, text=True, capture_output=True)
    (output / "collection.txt").write_text(collected.stdout+collected.stderr)
    if collected.returncode:
        return collected.returncode
    counts = {}
    for line in collected.stdout.splitlines():
        if "::" in line and line.split("::", 1)[0].endswith(".py"):
            name = line.split("::", 1)[0]
            counts[name] = counts.get(name, 0)+1
    if not counts:
        parser.error("no test cases collected; qualification cannot pass")
    shards = [[] for _ in range(args.workers)]
    sizes = [0]*args.workers
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        index = min(range(args.workers), key=lambda i: sizes[i])
        shards[index].append(name)
        sizes[index] += count
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", QT_QPA_PLATFORM="offscreen")

    def run(index):
        started = time.monotonic()
        report = output / f"shard-{index+1:02d}.xml"
        # Automatic delayed traceback dumping can deadlock CPython while
        # cancelling the dumper after a long Numba compilation. This option
        # is diagnostic only; disabling it changes no test or numerical gate.
        command = [sys.executable, "-m", "pytest", "-vv", "-o", "faulthandler_timeout=0",
                   f"--junitxml={report}", *sorted(shards[index])]
        with (output / f"shard-{index+1:02d}.log").open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        row = dict(shard=index+1, returncode=result.returncode, seconds=time.monotonic()-started,
                   files=shards[index], expected_tests=sizes[index])
        if report.is_file():
            suites = ET.parse(report).getroot().iter("testsuite")
            totals = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
            for suite in suites:
                for key in totals:
                    totals[key] += int(suite.get(key, 0))
            row.update(totals)
        return row

    (output / "plan.json").write_text(json.dumps(dict(expected_tests=sum(sizes), shards=shards), indent=2)+"\n")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, range(args.workers)))
    report = dict(schema=("matrix.reference.selected_module_tests.v1" if selected
                          else "matrix.reference.full_local_tests.v1"), full_suite=not bool(selected),
                  selected_modules=selected, expected_tests=sum(sizes),
                  passed=all(row["returncode"] == 0 for row in rows), shards=rows)
    (output / "summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key: value for key, value in report.items() if key != "shards"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
