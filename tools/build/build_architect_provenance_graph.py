#!/usr/bin/env python3
"""Build a compact provenance graph from unified electronic records."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--root", type=Path, required=True); p.add_argument("--output", type=Path, required=True); args = p.parse_args()
    nodes = []; edges = []
    for path in sorted(args.root.rglob("*.cm5_mayer.json")):
        d = json.loads(path.read_text(encoding="utf-8")); ident = str(d.get("identifier", path.stem)); base = ident.replace(":", "_")
        ids = {"geometry": base + ":geometry", "qm": base + ":qm", "electronic": base + ":electronic", "synthon": base + ":synthon", "zaff": base + ":zaff"}
        nodes.extend({"id": node_id, "kind": kind, "identifier": ident} for kind, node_id in ids.items())
        edges.extend({"source": ids[left], "target": ids[right], "relation": relation} for left, right, relation in (("geometry", "qm", "evaluated_at"), ("qm", "electronic", "produces"), ("electronic", "synthon", "derives"), ("synthon", "zaff", "parameterizes")))
    payload = {"schema": "matrix.architect.provenance_graph.v1", "nodes": nodes, "edges": edges}
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"); print(f"GRAPH {len(nodes)} nodes {len(edges)} edges"); return 0
if __name__ == "__main__": raise SystemExit(main())
