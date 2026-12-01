#!/usr/bin/env python3
"""Generate a compact package/entrypoint contract table."""
from __future__ import annotations
import argparse, re
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--root", type=Path, default=Path("packages")); p.add_argument("--output", type=Path, required=True); args = p.parse_args(); rows=[]
    for manifest in sorted(args.root.glob("*/pyproject.toml")):
        text=manifest.read_text(encoding="utf-8"); name=re.search(r'^name\s*=\s*["\']([^"\']+)',text,re.M); scripts=re.findall(r'^([A-Za-z0-9_-]+)\s*=\s*["\']([^"\']+)',text,re.M); rows.append((name.group(1) if name else manifest.parent.name, ", ".join(f"`{key}` → `{value}`" for key,value in scripts) or "—"))
    lines=["# MATRIX tool contract matrix","","| Package | Entrypoints |","|---|---|"]+[f"| {name} | {scripts} |" for name,scripts in rows]; args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text("\n".join(lines)+"\n",encoding="utf-8"); print(f"GENERATED {len(rows)} package rows"); return 0
if __name__=="__main__": raise SystemExit(main())
