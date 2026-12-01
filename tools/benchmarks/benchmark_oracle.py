#!/usr/bin/env python3
"""Reproducible wall-clock benchmark for ORACLE perception."""
from __future__ import annotations
import argparse, json, platform, time, resource
from pathlib import Path
from matrix_oracle import analyze_structure

def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("source", type=Path); parser.add_argument("--repeats", type=int, default=3); parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(); times=[]
    for index in range(args.repeats):
        output = args.source.with_name(f".oracle-benchmark-{index}.xyzin")
        start=time.perf_counter(); analyze_structure(args.source, output); times.append(time.perf_counter()-start)
        output.unlink(missing_ok=True)
    print(json.dumps({"schema":"matrix.oracle.benchmark.v1","machine":platform.machine(),"workers":args.workers,"repeats":args.repeats,"seconds":times,"mean_seconds":sum(times)/len(times),"max_rss_kb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, indent=2))
    return 0
if __name__ == "__main__": raise SystemExit(main())
