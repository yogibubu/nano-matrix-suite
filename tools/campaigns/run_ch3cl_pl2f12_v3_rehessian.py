#!/usr/bin/env python3
"""Restart CH3Cl/PL2F12_lite from its last point with a fresh DFT Hessian."""

from pathlib import Path

if __package__:
    from . import run_ch3f_pl2f12_v3_retry as job
else:
    import run_ch3f_pl2f12_v3_retry as job


job.CAMPAIGN_ROOT = Path(
    "/example/compute-workspace/Documents/MATRIX-projects/ch3cl-pl2f12-v3-rehessian-20260911"
)
job.PROJECT_NAME = "ch3cl-04-pl2-lite-f12-v3-rehessian"
job.LAST_GEOMETRY = (
    job.PROJECTS_ROOT
    / "ch3cl-04-pl2-lite-f12-v3-from-l2f12/outputs/"
      "ch3cl-04-pl2-lite-f12-v3-from-l2f12.optimized.xyzin"
)
job.SOURCE = job.CAMPAIGN_ROOT / "inputs/ch3cl-last-accepted.xyz"
job.RESTART_MODE = "new_project_from_last_accepted_pl2f12_geometry"


if __name__ == "__main__":
    raise SystemExit(job.main())
