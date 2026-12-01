#!/usr/bin/env python3
"""Run CH3Cl/PL2F12_lite v3 from the converged L2F12 geometry."""

from __future__ import annotations

import os
from pathlib import Path

if __package__:
    from . import run_ch3f_pl2f12_v3_retry as job
else:
    import run_ch3f_pl2f12_v3_retry as job


CAMPAIGN_ROOT = Path(
    "/example/compute-workspace/Documents/MATRIX-projects/ch3cl-pl2f12-v3-from-l2f12-20260911"
)
def main() -> int:
    CAMPAIGN_ROOT.mkdir(parents=True, exist_ok=True)
    (CAMPAIGN_ROOT / "watcher.pid").write_text(f"{os.getpid()}\n")
    job.CAMPAIGN_ROOT = CAMPAIGN_ROOT
    job.PROJECT_NAME = "ch3cl-04-pl2-lite-f12-v3-from-l2f12"
    job.LAST_GEOMETRY = (
        job.PROJECTS_ROOT
        / "ch3cl-01-l2-f12/outputs/ch3cl-01-l2-f12.optimized.xyzin"
    )
    job.SOURCE = CAMPAIGN_ROOT / "inputs/ch3cl-l2f12.xyz"
    return job.main()


if __name__ == "__main__":
    raise SystemExit(main())
