"""Remote-only reproducible evidence for separate metal coordination."""
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import matrix_chem
from matrix_chem import calculate_metal_coordination
from matrix_chem.native_topology import native_topology_build_info
from matrix_chem.topology.metal_coordination import coordination_switch_jets

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
result = {"host": platform.node(), "platform": platform.platform(),
          "python": platform.python_version(), "matrix_chem": matrix_chem.__file__,
          "native": native_topology_build_info(), "source_sha256": {}}
for path in sorted((ROOT / "packages/matrix-chem/src/matrix_chem").rglob("*")):
    if path.suffix in {".py", ".cpp", ".hpp"} and not path.name.startswith("._"):
        result["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
result["clusters"] = {}
for name, sample in json.loads((BASE / "cluster_geometries.json").read_text()).items():
    p = calculate_metal_coordination(sample["coordinates"], sample["Z"], backend="python")
    c = calculate_metal_coordination(sample["coordinates"], sample["Z"], backend="compiled")
    result["clusters"][name] = {"counts": p.metal_metal.tolist(),
                                "max_native_error": float(np.max(abs(p.metal_metal-c.metal_metal)))}
r = np.linspace(0, 6, 1003)
p = coordination_switch_jets(r, 3.0345, 3.4885, backend="python")
c = coordination_switch_jets(r, 3.0345, 3.4885, backend="compiled")
result["max_native_jet_errors"] = np.max(abs(p-c), axis=0).tolist()
if platform.system() == "Darwin":
    import torch
    result["torch"] = torch.__version__
    result["mps_available"] = torch.backends.mps.is_available()
    rng = np.random.default_rng(20261230)
    x = rng.uniform(-5, 5, (300, 3)); z = rng.choice([47, 6, 7, 8], len(x))
    os.environ["MATRIX_DEVICE"] = "cpu"
    p = calculate_metal_coordination(x, z, backend="python")
    os.environ["MATRIX_DEVICE"] = "mps"
    os.environ["MATRIX_TOPOLOGY_GPU_MIN_ATOMS"] = "1"
    os.environ["MATRIX_DEVICE_STRICT"] = "1"
    c = calculate_metal_coordination(x, z, backend="compiled")
    result["mps"] = {"screening": c.screening_backend,
                      "same_pairs": bool(np.array_equal(p.pair_indices, c.pair_indices)),
                      "max_metal_error": float(np.max(abs(p.metal_metal-c.metal_metal))),
                      "max_ligand_error": float(np.max(abs(p.metal_ligand-c.metal_ligand)))}
print(json.dumps(result, indent=2, allow_nan=False))
