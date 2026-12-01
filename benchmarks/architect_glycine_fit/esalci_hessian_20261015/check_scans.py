# ruff: noqa: F403, F405

from fit import *
from matrix_architect.asymptotic_pic import asymptotic_pic_correction_design
from matrix_chem.geometry_alignment import kabsch_rotation


def nonbonded(xyz, config, topology, charges):
    result = nonbonded_cartesian_hessian_components(
        xyz / BOHR,
        np.array([6, 8, 8, 1, 6, 1, 1, 7, 1, 1]),
        topology,
        charges=charges,
        charge_source="frozen PCS2 diagnostic",
        electrostatic=True,
        uff_vdw=True,
        vdw_model=config["vdw_model"],
        one_four_scale=config["nonbonded_14_scale"],
        vdw_radius_scale=1.0,
        vdw_well_depth_scale=1.0,
        vdw_damping_scale=config["vdw_damping_scale"],
        vdw_damping_exponent=config["vdw_damping_exponent"],
        electrostatic_model=config["electrostatic_model"],
        electrostatic_gaussian_width_scale=config["electrostatic_gaussian_width_scale"],
        topology_scaling=config["topology_scaling"],
        topology_switch_alpha_per_angstrom=config["topology_switch_alpha_per_angstrom"],
    )
    return result.total_energy, result.total_gradient / BOHR


def main():
    p, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    _, old = pickle.load(open(PREVIOUS / "zaff2_reference.pkl", "rb"))
    result = pickle.load(open(OUT / "local_fit.pkl", "rb"))
    factor = [v.factors for v in result.corrections]
    c = np.array([v.coefficient for v in result.corrections])
    q = np.load(OUT / "zaff2_point_residuals.npz")
    reference = np.load(OUT / "qm_stencil.npz")["coordinates"][0]
    R = kabsch_rotation(q["reference"], reference)
    old0 = EG(old, p, q["reference"])[0]
    new0 = EG(base, p, reference)[0]
    specification = json.loads(
        (ROOT / "docs/reports/architect_glycine_spectral_candidate_20261015.json").read_text()
    )
    old_config = dict(specification["complete_nonbonded_config"])
    new_config = current_nonbonded_config()
    charges = np.asarray(specification["atomic_charges"])
    topology = topology_bonds_from_xyzin(PREVIOUS / "glycine.xyzin")
    old_nb0, _ = nonbonded(q["reference"], old_config, topology, charges)
    new_nb0, _ = nonbonded(reference, new_config, topology, charges)
    ee = []
    gg = []
    xx = []
    targete = []
    targetg = []
    for j, oldx in enumerate(q["coordinates"]):
        x = (oldx - q["reference"].mean(0)) @ R + reference.mean(0)
        eo, go = EG(old, p, oldx)
        en, gn = EG(base, p, x)
        old_nbe, old_nbg = nonbonded(oldx, old_config, topology, charges)
        new_nbe, new_nbg = nonbonded(x, new_config, topology, charges)
        old_nbg = old_nbg.reshape(-1, 3).dot(R).ravel()
        de, dg = asymptotic_pic_correction_design(field, p, x, factor)
        nonbonded_delta = (old_nbe - old_nb0) - (new_nbe - new_nb0)
        targete.append(eo - old0 + q["y"][j] - en + new0 + nonbonded_delta)
        targetg.append(
            (go + q["g"][j]).reshape(-1, 3).dot(R).ravel()
            - gn
            + old_nbg
            - new_nbg
        )
        ee.append(
            (
                en
                - new0
                + new_nbe
                - new_nb0
                + de @ c
                - (eo - old0 + old_nbe - old_nb0 + q["y"][j])
            )
            * CM
        )
        gg.append(
            gn
            + new_nbg
            + dg @ c
            - (go + q["g"][j]).reshape(-1, 3).dot(R).ravel()
            - old_nbg
        )
        xx.append(x)
        if j % 50 == 0:
            print("scan checks", j, flush=True)
    np.savez_compressed(
        OUT / "point_residuals.npz",
        coordinates=xx,
        energies=targete,
        gradients=targetg,
        train=q["train"],
        validation=q["validation"],
    )
    np.savez_compressed(
        OUT / "scan_validation.npz",
        energy_error_cm=ee,
        gradient_error_Eh_angstrom=gg,
        coordinates=xx,
    )
    report = {}
    for name, indices in [
        ("NH2_scan", np.arange(36)),
        ("local_saved_points", np.arange(36, 152)),
        ("CC_scan", np.arange(152, 216)),
    ]:
        report[name] = {
            "points": len(indices),
            "max_energy_error_cm": float(np.max(abs(np.array(ee)[indices]))),
            "rms_energy_error_cm": float(np.sqrt(np.mean(np.array(ee)[indices] ** 2))),
            "max_gradient_error_Eh_angstrom": float(np.max(abs(np.array(gg)[indices]))),
        }
    report["nonbonded_weighting"] = {
        "old": "discrete_graph",
        "new": "continuous_erf_paths",
        "switch_alpha_per_angstrom": 12.0,
        "vdw": "Exp-PE only; no D3 or D4 runtime term",
    }
    (OUT / "scan_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
