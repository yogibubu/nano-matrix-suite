#!/usr/bin/env python3
"""Confirm full virtual counts and completion from the isolated Oracle data."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"docs/reports/tda_jk_finalization_20261022"
protocol=json.loads((OUT/"protocol.json").read_text())
counts={}
for p in (OUT/"holdout").glob("*/reference.npz"):
    with np.load(p,allow_pickle=False) as data:
        counts[p.parent.name]=int(np.count_nonzero(data["occupations"]<1))
names=[c["system"]+"_"+m.lower() for c in protocol["holdout"] for m in protocol["methods"]]
names += [c["system"]+"_"+c["method"].lower()+"_avtz" for c in protocol["basis_checks"]]
complete={n:(OUT/"holdout"/n/"result.json").exists() for n in names}
report=dict(full_virtual_counts=counts,holdout_reference_complete=complete,
    note="Full count read independently from exported reference occupations; no reduced window inferred to be full.")
(OUT/"reference_audit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
