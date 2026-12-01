"""Evidence checks shared by electronic-backend-independent ME workflows."""

from pathlib import Path
import hashlib
import json


def audit_input_artifacts(root, specifications):
    """Inspect declared artifacts and explicit nested qualification fields.

    No scientific validity is inferred from file existence. Optional JSON
    checks require exact values, e.g. a model flag equal to True. This makes
    a partial LAM/SAM test distinguishable from a full adiabatic qualification.
    """
    root = Path(root)
    rows = []
    for specification in specifications:
        path = root / specification["path"]
        row = dict(
            name=specification["name"],
            path=specification["path"],
            exists=path.is_file(),
            qualified=False,
        )
        if path.is_file():
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            checks = specification.get("checks", {})
            if checks:
                payload = json.loads(path.read_text())
                observed = {}
                for key, expected in checks.items():
                    value = payload
                    for field in key.split("."):
                        value = value.get(field) if isinstance(value, dict) else None
                    observed[key] = value
                row["observed"] = observed
                row["qualified"] = all(
                    observed[key] == expected for key, expected in checks.items()
                )
            else:
                row["qualified"] = False
                row["reason"] = "artifact exists; no independent qualification field supplied"
        rows.append(row)
    return dict(
        schema="matrix.kinetics.master_equation.input_audit.v1",
        artifacts=rows,
        qualified=all(row["qualified"] for row in rows),
    )
