"""ARCHITECT construction of explicitly partitioned Gupta + ZAFF seed fields."""
from copy import deepcopy
from matrix_zaff.gupta import (
    AG_CLUSTER_LENGTH_RESCALED, CLERI_ROSATO_AG, CLERI_ROSATO_AU, GUPTA_SCHEMA, GuptaParameters,
    AG20_ANGULAR_GUPTA, AG20_ANGULAR_THREE_BODY, GuptaThreeBodyParameters,
    GUPTA_THREE_BODY_SCHEMA, AG20_ANGULAR_PROFILE,
    AG20_38_ANGULAR_GUPTA, AG20_38_ANGULAR_THREE_BODY, AG20_38_ANGULAR_PROFILE,
    AU20_38_ANGULAR_GUPTA, AU20_38_ANGULAR_THREE_BODY, AU20_38_ANGULAR_PROFILE,
    gupta_energy_gradient, gupta_hessian_vector_product, validate_gupta_clusters,
)


def attach_gupta_cluster(model, atom_indices, *, element, parameters, three_body=None,
                         three_body_status='PROVISIONAL', three_body_profile=None):
    """Copy a seed field and replace its cluster-internal vdW by Gupta.

    Cross metal/ligand vdW, all electrostatics and charge response are retained.
    Gupta fits neutral metallic cohesion; charged/response models require their
    own residual fit. No molecular bonded terms may involve these metal atoms.
    """
    from matrix_zaff.seed_runtime import ZAFF_SEED_MODEL_SCHEMA
    if model.get("schema") != ZAFF_SEED_MODEL_SCHEMA:
        raise ValueError("Gupta attachment requires a ZAFF seed model")
    if not isinstance(parameters, GuptaParameters):
        raise TypeError("parameters must be GuptaParameters")
    if three_body is not None and not isinstance(three_body, GuptaThreeBodyParameters):
        raise TypeError("three_body must be GuptaThreeBodyParameters")
    result = deepcopy(model)
    result.setdefault("metallic_clusters", []).append({
        "schema": GUPTA_SCHEMA, "element": str(element), "atoms": list(atom_indices),
        "parameters_eV_angstrom": parameters.to_dict(), "internal_vdw": "REPLACE_WITH_GUPTA",
        "electrostatics": "RETAIN_HOST", "scope": "SMALL_CLUSTER_NONPERIODIC_NO_CUTOFF",
    })
    if three_body is not None:
        result['metallic_clusters'][-1].update(
            three_body=dict(schema=GUPTA_THREE_BODY_SCHEMA, parameters=three_body.to_dict(),
                            parameter_status=three_body_status, profile_id=three_body_profile),
            three_body_required=True,
            scope='SMALL_CLUSTER_NONPERIODIC_GUPTA_ALL_PAIRS_ANGULAR_CUTOFF')
    validate_gupta_clusters(result)
    return result


__all__ = ["GuptaParameters", "CLERI_ROSATO_AG", "CLERI_ROSATO_AU", "AG_CLUSTER_LENGTH_RESCALED",
           "gupta_energy_gradient", "gupta_hessian_vector_product", "attach_gupta_cluster",
           "GuptaThreeBodyParameters", "AG20_ANGULAR_GUPTA", "AG20_ANGULAR_THREE_BODY",
           "AG20_ANGULAR_PROFILE", "attach_ag20_angular_cluster"]


def attach_ag20_angular_cluster(model, atom_indices):
    """Attach the matched Ag20-fitted Gupta and three-body parameter set.

    The form can be evaluated at other sizes; the fit establishes no size
    transferability. Au and legacy Gupta models are unaffected.
    """
    return attach_gupta_cluster(model, atom_indices, element='Ag',
        parameters=AG20_ANGULAR_GUPTA, three_body=AG20_ANGULAR_THREE_BODY,
        three_body_status='FITTED', three_body_profile=AG20_ANGULAR_PROFILE)


def attach_metal_ligand_forcefield(model, metal_indices, ligand_indices, *, element,
                                 gupta_parameters, contact_parameters, cappelli,
                                 ligand_charges, ring_indices, lone_pair_indices,
                                 nonbonded_parameters, functional=None, gupta_three_body=None,
                                 gupta_three_body_status='PROVISIONAL', gupta_three_body_profile=None):
    """Compile the fitted partition for native ZAFF E/G/H/Hv consumers.

    Ring/lone-pair indices are local to the ligand. Nonbonded parameters map
    element symbols to (rmin_half_angstrom, epsilon_kcal_per_mol).
    """
    from matrix_zaff.metal_contact import SCHEMA, validate_metal_contacts
    result = attach_gupta_cluster(model, metal_indices, element=element,
                                  parameters=gupta_parameters, three_body=gupta_three_body,
                                  three_body_status=gupta_three_body_status,
                                  three_body_profile=gupta_three_body_profile)
    result['charge_response'] = {'default_model':'frozen_gaussian'}
    ligand, metal = list(ligand_indices), list(metal_indices)
    for atom in ligand + metal:
        symbol = result['atoms'][atom]
        radius, epsilon = nonbonded_parameters[symbol]
        result['nonbonded_atoms'][atom].update(rmin_half_angstrom=float(radius),
            epsilon_hartree=float(epsilon)/627.5094740631,
            atomic_charge=(float(ligand_charges[ligand.index(atom)]) if atom in ligand else 0.))
    if functional is None and 'pi_damping_A' in contact_parameters:
        functional = dict(directional_morse_repulsion=True,n_angle=4,ring_normal_power=4,coordination_scaled_ring=True)
    result.setdefault('metal_ligand_contacts',[]).append(dict(schema=SCHEMA,element=element,
        metal_atoms=metal,ligand_atoms=ligand,parameters=dict(contact_parameters),
        cappelli={k:float(cappelli[k]) for k in ('alpha0_bohr3','hardness_hartree','charge_width_bohr','dipole_width_bohr')},
        ligand_charges_e=list(map(float,ligand_charges)),ring_indices=list(ring_indices),
        lone_pair_indices=list(lone_pair_indices),functional=dict(functional or {})))
    validate_metal_contacts(result)
    return result

__all__ += ['attach_metal_ligand_forcefield']


def attach_au20_38_angular_cluster(model, atom_indices):
    """Attach the matched Au QCD-isomer Gupta and environment/angular fit."""
    return attach_gupta_cluster(model, atom_indices, element='Au',
        parameters=AU20_38_ANGULAR_GUPTA, three_body=AU20_38_ANGULAR_THREE_BODY,
        three_body_status='FITTED', three_body_profile=AU20_38_ANGULAR_PROFILE)


__all__ += ["AU20_38_ANGULAR_GUPTA", "AU20_38_ANGULAR_THREE_BODY",
            "AU20_38_ANGULAR_PROFILE", "attach_au20_38_angular_cluster"]


def attach_ag20_38_angular_cluster(model, atom_indices):
    """Attach the current author-supplied paired Ag20/Ag38 angular profile."""
    return attach_gupta_cluster(model, atom_indices, element='Ag',
        parameters=AG20_38_ANGULAR_GUPTA, three_body=AG20_38_ANGULAR_THREE_BODY,
        three_body_status='FITTED', three_body_profile=AG20_38_ANGULAR_PROFILE)


__all__ += ["AG20_38_ANGULAR_GUPTA", "AG20_38_ANGULAR_THREE_BODY",
            "AG20_38_ANGULAR_PROFILE", "attach_ag20_38_angular_cluster"]
