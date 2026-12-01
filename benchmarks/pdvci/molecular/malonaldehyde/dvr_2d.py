"""Pruned two-coordinate reaction-surface DVR for malonaldehyde.

Coordinates are q=(r_HO2-r_HO1)/2 and s=(r_HO1+r_HO2)/2.  The electronic
surface and the mass metric induced by the Eckart-aligned relaxed Cartesian
surface are interpolated by a triangular finite-element mesh.  The remaining
19 modes contribute an adiabatic harmonic ZPE on the sampled (q,s) surface. This is a
reduced-dimensional variational model, not Bowman's full-dimensional DMC
calculation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial import ConvexHull, Delaunay

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_smith.models import GICPrimitive
from matrix_smith.numerics import _analytic_b_row


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
HARTREE_TO_CM = 219474.6313705
CM_TO_KJ_MOL = 0.01196265656
KJ_MOL_TO_CM = 83.593472251
KINETIC_CM_ANGSTROM2_AMU = 16.857629206
PRIMITIVES = (
    GICPrimitive("HO8", "HO8", "BOND", "R", (7, 8)),
    GICPrimitive("HO9", "HO9", "BOND", "R", (7, 9)),
)


def calibration(q: float, enabled: bool, q_min: float, height: float) -> float:
    if not enabled or abs(q) >= q_min:
        return 0.0
    return height * np.cos(np.pi * abs(q) / (2 * q_min)) ** 4


def bath_zpe(q: np.ndarray, s: np.ndarray, model: str) -> np.ndarray:
    """Interpolate either the old q-only bath or its transverse correction."""
    bath = json.loads((RESULTS / "projected_bath.json").read_text())["points"]
    along_path = [(item["q_angstrom"], item["s_angstrom"], item["bath_zpe_cm"])
                  for name, item in bath.items() if not name.startswith("bath_q")]
    q_path, s_path, zpe_path = (np.asarray(values) for values in zip(*along_path, strict=True))
    order = np.argsort(q_path)
    baseline = PchipInterpolator(q_path[order], zpe_path[order], extrapolate=True)
    reference_s = PchipInterpolator(q_path[order], s_path[order], extrapolate=True)
    values = baseline(q)
    if model == "q":
        return values
    if model != "qs":
        raise ValueError(f"unknown bath model: {model}")

    anchors = np.asarray((0.00, 0.12, 0.24, 0.36, 0.48, 0.66))
    coefficients = []
    for anchor in anchors[:-1]:
        samples = [(item["s_angstrom"], item["bath_zpe_cm"])
                   for item in bath.values()
                   if abs(item["q_angstrom"] - anchor) < 1e-4]
        if len(samples) < 3:
            raise ValueError(f"insufficient transverse bath points near q={anchor}")
        s_sample, zpe_sample = (np.asarray(values) for values in zip(*samples, strict=True))
        displacement = s_sample - reference_s(anchor)
        design = np.column_stack((displacement, displacement**2))
        fit = np.linalg.lstsq(design, zpe_sample - baseline(anchor), rcond=None)[0]
        coefficients.append(fit)
    # Keep the last measured transverse response in the high-energy outer region.
    coefficients.append(coefficients[-1])
    coefficients = np.asarray(coefficients)
    dq = np.clip(q, anchors[0], anchors[-1])
    ds = np.clip(s - reference_s(q), -0.12, 0.12)
    linear = PchipInterpolator(anchors, coefficients[:, 0])(dq)
    quadratic = PchipInterpolator(anchors, coefficients[:, 1])(dq)
    return values + linear * ds + quadratic * ds**2


def load_mesh_data(calibrated: bool, bath_model: str):
    records = []
    for name in ("surface.json", "path_refinement_surface.json",
                 "transverse_refinement_surface.json", "surface_bounds.json",
                 "surface_interior.json", "surface_well.json"):
        if not (RESULTS / name).exists():
            continue
        records.extend(json.loads((RESULTS / name).read_text())["records"])
    # A valley point can be intentionally repeated in the transverse pass.
    # Retain the lower optimized energy at an identical (q,s) pair.
    unique_records = {}
    for record in records:
        # Serialization and constraint arithmetic can differ by a few ulps;
        # treat physically identical grid points as one mesh vertex.
        key = (round(record["q_angstrom"], 8), round(record["s_angstrom"], 8))
        if key not in unique_records or record["energy_hartree"] < unique_records[key]["energy_hartree"]:
            unique_records[key] = record
    records = list(unique_records.values())
    minimum = read_gaussian_fchk(RESULTS / "minimum.fchk")
    masses = np.repeat(minimum.masses_amu, 3)
    raw_q, raw_s, raw_v, raw_g, raw_xyz = [], [], [], [], []
    for record in records:
        q, s = round(record["q_angstrom"], 8), round(record["s_angstrom"], 8)
        xyz = np.asarray(record["xyz_angstrom"], dtype=float)
        b_r = np.array([_analytic_b_row(p, xyz) for p in PRIMITIVES])
        g_r = (b_r / masses[None, :]) @ b_r.T
        # q=(r2-r1)/2; s=(r1+r2)/2, hence B_(q,s)=A B_(r1,r2).
        transform = np.array([[-.5, .5], [.5, .5]])
        g_qs = transform @ g_r @ transform.T
        if q == 0.0:
            g_qs[0, 1] = g_qs[1, 0] = 0.0
        if np.linalg.eigvalsh(g_qs).min() <= 0:
            raise ValueError(f"non-positive Wilson metric at {record['label']}")
        raw_q.append(q)
        raw_s.append(s)
        raw_v.append((record["energy_hartree"] - minimum.total_energy_hartree) * HARTREE_TO_CM)
        raw_g.append(g_qs)
        raw_xyz.append(xyz)
    points = np.column_stack((raw_q, raw_s))

    correction_data = json.loads((RESULTS / "barrier_calibration.json").read_text())
    q_min = correction_data["minimum_q_abs_angstrom"]
    height = correction_data["saddle_correction_kj_mol"]
    potential = np.asarray(raw_v) + np.array([
        calibration(q, calibrated, q_min, height) * KJ_MOL_TO_CM for q in raw_q
    ])

    if bath_model != "none":
        zpe_reference = bath_zpe(np.asarray([q_min]),
                                 np.asarray([json.loads((RESULTS / "projected_bath.json").read_text())
                                             ["points"]["minimum"]["s_angstrom"]]),
                                 bath_model)[0]
        potential += bath_zpe(np.asarray(raw_q), np.asarray(raw_s), bath_model) - zpe_reference
    # The reaction-surface metric must include motion of the relaxed bath
    # geometry. Build the induced Cartesian mass metric after Eckart alignment;
    # the OH-only Wilson block above is retained as an audit reference.
    reference = read_gaussian_fchk(RESULTS / "transfer_ts.fchk").cartesian_coordinates_bohr * 0.529177210903
    reference -= np.average(reference, axis=0, weights=minimum.masses_amu)
    aligned = []
    for xyz in raw_xyz:
        centered = xyz - np.average(xyz, axis=0, weights=minimum.masses_amu)
        left, _, right = np.linalg.svd((centered * minimum.masses_amu[:, None]).T @ reference)
        proper = np.diag([1., 1., np.linalg.det(left @ right)])
        aligned.append(centered @ left @ proper @ right)
    aligned = np.asarray(aligned)
    covariant = []
    point_scale = np.array([.10, .08])
    for i, center in enumerate(points):
        delta = (points - center) / point_scale
        distance2 = np.sum(delta * delta, axis=1)
        neighbors = np.argsort(distance2)[:14]
        design = np.column_stack((np.ones(len(neighbors)), delta[neighbors]))
        weights = 1.0 / (1.0 + distance2[neighbors])
        root_weight = np.sqrt(weights)
        values = aligned[neighbors].reshape(len(neighbors), -1)
        coeff = np.linalg.lstsq(design * root_weight[:, None], values * root_weight[:, None], rcond=None)[0]
        jacobian = np.column_stack((coeff[1] / point_scale[0], coeff[2] / point_scale[1]))
        g_cov = jacobian.T @ (minimum.masses_amu.repeat(3)[:, None] * jacobian)
        if points[i, 0] == 0.0:
            g_cov[0, 1] = g_cov[1, 0] = 0.0
        if np.linalg.eigvalsh(g_cov).min() <= 1e-7:
            raise ValueError(f"singular relaxed-surface mass metric near {points[i]}")
        covariant.append(np.linalg.inv(g_cov))
    return points, potential, np.asarray(covariant), q_min, height


def triangulate(points, potential, metric):
    tri = Delaunay(points)
    hull = ConvexHull(points)
    simplices = tri.simplices.copy()
    xy = points[simplices]
    area2 = np.abs(np.linalg.det(np.stack((xy[:, 1] - xy[:, 0],
                                           xy[:, 2] - xy[:, 0]), axis=-1)))
    # Delaunay can retain exactly collinear points as zero-area cells along a
    # straight sampled boundary. They contain no physical integration area.
    simplices = simplices[area2 > 1e-10]
    return points.copy(), potential.copy(), metric.copy(), simplices, hull.vertices


def refine(points, potential, metric, simplices):
    edge_ids: dict[tuple[int, int], int] = {}
    new_points = list(points)
    new_potential = list(potential)
    new_metric = list(metric)

    def midpoint(i: int, j: int) -> int:
        edge = tuple(sorted((int(i), int(j))))
        if edge not in edge_ids:
            edge_ids[edge] = len(new_points)
            new_points.append((points[i] + points[j]) / 2)
            new_potential.append((potential[i] + potential[j]) / 2)
            new_metric.append((metric[i] + metric[j]) / 2)
        return edge_ids[edge]

    children = []
    for i, j, k in simplices:
        ij, jk, ki = midpoint(i, j), midpoint(j, k), midpoint(k, i)
        children.extend(((i, ij, ki), (ij, j, jk), (ki, jk, k), (ij, jk, ki)))
    new_points, new_potential, new_metric = map(np.asarray, (new_points, new_potential, new_metric))
    return new_points, new_potential, new_metric, np.asarray(children, dtype=int)


def boundary_nodes(points: np.ndarray, hull_vertices: np.ndarray) -> np.ndarray:
    hull_points = points[hull_vertices]
    mask = np.zeros(len(points), dtype=bool)
    for i in range(len(hull_points)):
        a, b = hull_points[i], hull_points[(i + 1) % len(hull_points)]
        edge = b - a
        cross = np.abs(edge[0] * (points[:, 1] - a[1]) - edge[1] * (points[:, 0] - a[0]))
        dot = (points - a) @ edge
        mask |= (cross < 1e-10) & (dot >= -1e-10) & (dot <= edge @ edge + 1e-10)
    return mask


def assemble(points, potential, metric, simplices):
    rows, cols, kvals, mvals, vvals = [], [], [], [], []
    for cell in simplices:
        xy = points[cell]
        twice_area = np.linalg.det(np.column_stack((xy[1] - xy[0], xy[2] - xy[0])))
        if twice_area < 0:
            cell = cell[[0, 2, 1]]
            xy = points[cell]
            twice_area = -twice_area
        area = twice_area / 2
        gradients = np.array([
            [xy[1, 1] - xy[2, 1], xy[2, 0] - xy[1, 0]],
            [xy[2, 1] - xy[0, 1], xy[0, 0] - xy[2, 0]],
            [xy[0, 1] - xy[1, 1], xy[1, 0] - xy[0, 0]],
        ]) / twice_area
        g = np.mean(metric[cell], axis=0)
        determinant = float(np.linalg.det(g))
        if determinant <= 0:
            raise ValueError("non-positive interpolated Wilson metric")
        weight = 1 / np.sqrt(determinant)
        k_local = KINETIC_CM_ANGSTROM2_AMU * area * weight * gradients @ g @ gradients.T
        mass_local = (area * weight / 12) * np.array([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]])
        # Integrate the linearly interpolated potential against P1 basis
        # functions exactly: int(V N_i N_j) = sum_k V_k int(N_i N_j N_k).
        v_local = np.empty((3, 3))
        nodal_v = potential[cell]
        for a in range(3):
            for b in range(3):
                if a == b:
                    others = [k for k in range(3) if k != a]
                    v_local[a, b] = area * weight * (
                        3 * nodal_v[a] + nodal_v[others[0]] + nodal_v[others[1]]) / 30
                else:
                    c = 3 - a - b
                    v_local[a, b] = area * weight * (
                        2 * nodal_v[a] + 2 * nodal_v[b] + nodal_v[c]) / 60
        for a in range(3):
            for b in range(3):
                rows.append(int(cell[a])); cols.append(int(cell[b]))
                kvals.append(float(k_local[a, b]))
                mvals.append(float(mass_local[a, b]))
                vvals.append(float(v_local[a, b]))
    shape = (len(points), len(points))
    k_mat = coo_matrix((kvals, (rows, cols)), shape=shape).tocsr()
    m_mat = coo_matrix((mvals, (rows, cols)), shape=shape).tocsr()
    v_mat = coo_matrix((vvals, (rows, cols)), shape=shape).tocsr()
    return k_mat + v_mat, m_mat


def solve(calibrated: bool, bath_model: str, refinements: int = 2):
    points, potential, metric, _, _ = load_mesh_data(calibrated, bath_model)
    points, potential, metric, simplices, hull_vertices = triangulate(points, potential, metric)
    for _ in range(refinements):
        points, potential, metric, simplices = refine(points, potential, metric, simplices)
    hull_vertices = ConvexHull(points).vertices
    boundary = boundary_nodes(points, hull_vertices)
    q_zero = np.abs(points[:, 0]) < 1e-10
    h, m = assemble(points, potential, metric, simplices)
    results = {}
    for parity in ("even", "odd"):
        fixed = boundary & ~q_zero
        if parity == "odd":
            fixed |= q_zero
        free = np.flatnonzero(~fixed)
        values = eigsh(h[free][:, free], M=m[free][:, free], k=3,
                       sigma=0.0, which="LM", tol=2e-8,
                       maxiter=100000, return_eigenvectors=False)
        results[parity] = np.sort(values)
    return {
        "nodes": int(len(points)),
        "triangles": int(len(simplices)),
        "ground_even_cm": float(results["even"][0]),
        "first_odd_cm": float(results["odd"][0]),
        "splitting_cm": float(results["odd"][0] - results["even"][0]),
        "even_levels_cm": results["even"].tolist(),
        "odd_levels_cm": results["odd"].tolist(),
    }


def main() -> None:
    out = {"method": "B3LYP-D3BJ/6-31+G* two-distance reaction-surface DVR",
           "electronic_surface": "2D constrained optimizations with all remaining coordinates relaxed",
           "kinetic_operator": "Laplace-Beltrami operator from the mass metric induced by Eckart-aligned relaxed Cartesian geometries",
           "finite_element": "triangular P1 finite elements; exact integration of the linearly interpolated potential over each element",
           "bath": "19-mode projected harmonic ZPE: compare q-only interpolation and a transverse (q,s) correction from ten additional Hessians",
           "bath_interpolation": "q-only PCHIP along acquired path; (q,s) adds an anchored quadratic in transverse displacement at five q slices, with the coefficients interpolated along q",
           "barrier_calibration": json.loads((RESULTS / "barrier_calibration.json").read_text()),
           "reference_context": "Bowman 2008 full-dimensional DMC and Q_im 1D; this model follows the Tew-Handy-Carter 2D reaction surface",
           "calculations": {}}
    for refined in (1, 2, 3, 4, 5):
        for calibrated in (False, True):
            for bath_model in ("none", "q", "qs"):
                if refined > 3 and (not calibrated or bath_model == "none"):
                    continue
                label = {"none": "electronic", "q": "bath", "qs": "bath_2d"}[bath_model]
                key = f"refine{refined}_{'calibrated' if calibrated else 'raw'}_{label}"
                out["calculations"][key] = solve(calibrated, bath_model, refined)
                print(key, out["calculations"][key], flush=True)
    (RESULTS / "dvr_2d.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
