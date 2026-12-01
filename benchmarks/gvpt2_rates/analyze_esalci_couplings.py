"""Separate potential and kinetic contributions to supplied physical edges."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_trinity.curvilinear_vpt2 import (
    SonicVPT2Input,
    _canonical_cubic_terms,
    _compiled_operator_couplings,
    _canonical_quartic_terms,
    _compiled_operator_matrix_element,
    _operator_terms_by_changed_modes,
    _resonance_kind,
)
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-directory", type=Path, required=True)
    parser.add_argument(
        "--edges",
        type=Path,
        required=True,
        help="JSON list of a/b occupation lists in original reference mode indices",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = np.load(args.field_directory / "dual_level_field.npz")
    prov = json.loads((args.field_directory / "provenance.json").read_text())
    mapping = np.asarray(prov["mode_map_low_to_high_one_based"]) - 1
    n = len(mapping)
    field = SonicVPT2Input(
        *(arrays[k] for k in ("f2", "f3", "f4", "g0", "g1", "g2")),
        float(arrays.get("pseudopotential_cm", 0)),
        quartic_coverage="semidiagonal",
        symmetry_actions=tuple(arrays["symmetry_actions"]),
    )
    op = GVPT2EffectiveOperator(field)
    tp = _canonical_cubic_terms(op.f3, np.zeros_like(op.g1), 0.0)
    qp = _canonical_quartic_terms(op.f4, np.zeros_like(op.g2))
    qi = _operator_terms_by_changed_modes(qp)
    qk = _canonical_quartic_terms(np.zeros_like(op.f4), op.g2)
    qki = _operator_terms_by_changed_modes(qk)
    pcache = {}

    def state(indices):
        x = [0] * n
        for i in indices:
            x[mapping[i - 1]] += 1
        return tuple(x)

    def potential(s):
        if s not in pcache:
            pcache[s] = _compiled_operator_couplings(s, tp)
        return pcache[s]

    rows = []
    for edge in json.loads(args.edges.read_text()):
        a, b = state(edge["a"]), state(edge["b"])
        kind = _resonance_kind(a, b)
        row = dict(
            edge,
            kind=kind,
            harmonic_gap_cm=op.harmonic(a) - op.harmonic(b),
            diagonal_gap_cm=op.diagonal(a) - op.diagonal(b),
            actual_operator_coupling_cm=float(np.real(op.coupling(a, b, reduced_polynomial=True))),
        )
        if kind == "1-2":
            total = op.cubic(a).get(b, 0).real
            pot = potential(a).get(b, 0).real
            row.update(cubic_potential_cm=pot, cubic_kinetic_cm=total - pot)
        else:
            ca, cb = op.cubic(a), op.cubic(b)
            pa, pb = potential(a), potential(b)
            vv = kk = vk = 0j
            paths = []
            for r in ca.keys() & cb.keys():
                va, vb = ca[r], cb[r]
                if op.resonant_fermi(a, r, va) or op.resonant_fermi(b, r, vb):
                    continue
                da, db = op.harmonic(a) - op.harmonic(r), op.harmonic(b) - op.harmonic(r)
                if min(abs(da), abs(db)) <= op.denominator_tolerance:
                    continue
                fac = 0.5 * (1 / da + 1 / db)
                p, q = pa.get(r, 0j), pb.get(r, 0j)
                ka, kb = va - p, vb - q
                v = np.conj(p) * q * fac
                k = np.conj(ka) * kb * fac
                cross = (np.conj(p) * kb + np.conj(ka) * q) * fac
                vv += v
                kk += k
                vk += cross
                low = [0] * n
                for i, j in enumerate(mapping):
                    low[i] = r[j]
                paths.append(
                    dict(
                        intermediate_original_occupation=low,
                        contribution_cm=float((v + k + cross).real),
                    )
                )
            directp = _compiled_operator_matrix_element(b, a, qp, qi).real
            directk = _compiled_operator_matrix_element(b, a, qk, qki).real
            generic = directp + directk + (vv + kk + vk).real
            row.update(
                quartic_potential_cm=directp,
                quartic_kinetic_cm=directk,
                cubic_second_VV_cm=vv.real,
                cubic_second_KK_cm=kk.real,
                cubic_second_cross_cm=vk.real,
                generic_effective_coupling_cm=generic,
                policy_override_cm=op.dd_coupling(a, b, kind) - generic,
                dominant_virtual_paths=sorted(paths, key=lambda x: -abs(x["contribution_cm"]))[:8],
            )
        rows.append(row)
    args.output.write_text(
        json.dumps(dict(field=str(args.field_directory), edges=rows), indent=2) + "\n"
    )
    for row in rows:
        print({k: v for k, v in row.items() if k != "dominant_virtual_paths"}, flush=True)


if __name__ == "__main__":
    main()
