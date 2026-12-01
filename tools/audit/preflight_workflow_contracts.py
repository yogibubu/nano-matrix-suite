#!/usr/bin/env python3
"""Side-effect-free Keymaker workflow contract preflight."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("plan", type=Path); p.add_argument("--root", type=Path, default=Path.cwd()); p.add_argument("--output", type=Path); args = p.parse_args(); data = json.loads(args.plan.read_text(encoding="utf-8")); errors = []
    steps = data.get("steps", []); ids = {str(step.get("id")) for step in steps}
    for step in steps:
        missing = [dep for dep in step.get("depends_on", []) if dep not in ids]
        errors.extend(f"{step.get('id')}:missing_dependency:{dep}" for dep in missing)
        for path in step.get("required_artifacts", []):
            if not (args.root / str(path)).exists(): errors.append(f"{step.get('id')}:missing_path:{path}")
    payload = {"schema": "matrix.keymaker.workflow_preflight.v1", "valid": not errors, "step_count": len(steps), "errors": errors}; text = json.dumps(payload, indent=2, sort_keys=True) + "\n"; print(text, end="")
    if args.output: args.output.write_text(text, encoding="utf-8")
    return 0 if not errors else 1
if __name__ == "__main__": raise SystemExit(main())
