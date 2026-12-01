from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from matrix_chem import (
    HALOGEN_SYMBOLS,
    XB_ACCEPTOR_SYMBOLS,
    evaluate_collective_variable,
    normalize_element_symbols,
)


KCAL_MOL_PER_HARTREE = 627.5094740631


def automatic_hydrogen_pi_interactions(
    coordinates: np.ndarray,
    elements: Sequence[str],
    covalent_bonds: Sequence[Sequence[int]],
    *,
    index_base: int = 1,
    minimum_ring_size: int = 5,
    maximum_ring_size: int = 7,
) -> list[dict[str, object]]:
    """Discover eligible ``X-H...pi`` contacts from topology and geometry.

    The routine is deliberately a proposal generator: it does not change the
    topology or add an energetic term.  A ring is eligible when it is a
    chordless, approximately planar 5--7 member cycle made of C/N/O/S atoms;
    donor atoms are N/O/S covalently bound to hydrogen.  ORACLE may supply an
    explicit aromatic-ring list when bond-order information is available; this
    fallback remains useful for external LINK clients that provide only a
    covalent graph.
    """

    xyz = np.asarray(coordinates, dtype=float)
    symbols = normalize_element_symbols(elements)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(symbols) != len(xyz):
        raise ValueError("automatic H-bond-pi detection needs matching elements and coordinates")
    graph = _bond_graph_from_pairs(len(symbols), covalent_bonds, index_base=index_base)
    donors: list[tuple[int, int]] = []
    for donor, neighbours in enumerate(graph):
        if symbols[donor] not in {"N", "O", "S"}:
            continue
        for hydrogen in neighbours:
            if symbols[hydrogen] == "H":
                donors.append((donor, hydrogen))
    rings = _eligible_pi_cycles(
        xyz,
        symbols,
        graph,
        minimum_ring_size=minimum_ring_size,
        maximum_ring_size=maximum_ring_size,
    )
    interactions: list[dict[str, object]] = []
    for donor, hydrogen in donors:
        for ring in rings:
            if donor in ring or hydrogen in ring:
                continue
            interactions.append(
                {
                    "donor": donor + index_base,
                    "hydrogen": hydrogen + index_base,
                    "acceptor_pi_group": [atom + index_base for atom in ring],
                    "index_base": index_base,
                    "source": "automatic-topology-geometry",
                }
            )
    return interactions


def automatic_halogen_bond_interactions(
    coordinates: np.ndarray,
    elements: Sequence[str],
    covalent_bonds: Sequence[Sequence[int]],
    *,
    index_base: int = 1,
) -> list[dict[str, object]]:
    """Discover directional ``A--X...Y`` contacts from topology and geometry.

    F/Cl/Br/I atoms provide the sigma-hole axis through their covalent
    neighbour; N/O/S atoms are proposed as acceptor sites.  The generator is
    intentionally conservative and returns proposals for the same smooth
    scorer used by the Pareto feature.  It does not modify topology or
    charges.
    """

    xyz = np.asarray(coordinates, dtype=float)
    symbols = tuple(str(value).strip().upper() for value in elements)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(symbols) != len(xyz):
        raise ValueError("automatic XB detection needs matching elements and coordinates")
    graph = _bond_graph_from_pairs(len(symbols), covalent_bonds, index_base=index_base)
    halogens = HALOGEN_SYMBOLS
    acceptors = XB_ACCEPTOR_SYMBOLS
    interactions: list[dict[str, object]] = []
    for halogen, symbol in enumerate(symbols):
        if symbol not in halogens:
            continue
        for anchor in sorted(graph[halogen]):
            axis = xyz[anchor] - xyz[halogen]
            axis_norm = float(np.linalg.norm(axis))
            if axis_norm <= 1.0e-12:
                continue
            for acceptor, acceptor_symbol in enumerate(symbols):
                if acceptor_symbol not in acceptors or acceptor in {anchor, halogen}:
                    continue
                if acceptor in graph[halogen]:
                    continue
                radial = xyz[acceptor] - xyz[halogen]
                distance = float(np.linalg.norm(radial))
                if distance <= 1.0e-12 or distance > 3.5:
                    continue
                angle = float(np.degrees(np.arccos(np.clip(np.dot(axis, radial) / (axis_norm * distance), -1.0, 1.0))))
                if angle < 140.0:
                    continue
                interactions.append(
                    {
                        "anchor": anchor + index_base,
                        "halogen": halogen + index_base,
                        "acceptor": acceptor + index_base,
                        "index_base": index_base,
                        "source": "automatic-topology-geometry",
                    }
                )
    return interactions


def halogen_bond_interaction_score(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    """Return a smooth directional ``A--X...Y`` halogen-bond score.

    ``anchor`` is the atom covalently bound to the halogen ``halogen`` and is
    required so that the sigma-hole direction is explicit.  The acceptor may
    be an atom or a planar pi group, using the same radial and pi-face kernels
    as hydrogen bonds.
    """

    if not isinstance(interaction, dict):
        raise ValueError("each halogen-bond interaction must be an object")
    halogen = int(interaction.get("halogen", interaction.get("donor", -1))) - index_base
    anchor = int(
        interaction.get("anchor", interaction.get("sigma_hole_anchor", -1))
    ) - index_base
    if min(halogen, anchor) < 0 or max(halogen, anchor) >= len(coordinates) or halogen == anchor:
        raise ValueError("a halogen bond needs valid halogen and anchor indices")
    if "acceptor" in interaction:
        acceptor = int(interaction["acceptor"]) - index_base
        if acceptor < 0 or acceptor >= len(coordinates) or acceptor in {halogen, anchor}:
            raise ValueError("halogen-bond interaction contains an invalid acceptor")
        acceptor_site = coordinates[acceptor]
        pi_score = 1.0
    else:
        raw_ring = interaction.get("acceptor_ring", interaction.get("acceptor_pi_group"))
        if not isinstance(raw_ring, list) or len(raw_ring) < 2:
            raise ValueError("a halogen bond needs acceptor or acceptor_ring")
        ring = tuple(int(value) - index_base for value in raw_ring)
        if any(value < 0 or value >= len(coordinates) for value in ring):
            raise ValueError("halogen-bond pi group contains an invalid atom")
        acceptor_site, pi_score = _pi_acceptor(
            {"acceptor_pi_group": list(raw_ring), "index_base": index_base},
            coordinates=coordinates,
            hydrogen_index=halogen,
            index_base=index_base,
            defaults=defaults,
        )
    radial = acceptor_site - coordinates[halogen]
    distance = float(np.linalg.norm(radial))
    axis = coordinates[anchor] - coordinates[halogen]
    denominator = float(np.linalg.norm(axis) * np.linalg.norm(radial))
    if denominator <= 1.0e-14:
        angle_degrees = 0.0
    else:
        cosine = float(np.clip(np.dot(axis, radial) / denominator, -1.0, 1.0))
        angle_degrees = float(np.degrees(np.arccos(cosine)))
    cutoff = float(
        interaction.get(
            "distance_cutoff_angstrom",
            defaults.get("xb_distance_cutoff_angstrom", 3.5),
        )
    )
    width = float(
        interaction.get("distance_width_angstrom", defaults.get("xb_distance_width_angstrom", 0.25))
    )
    angle_center = float(
        interaction.get("angle_center_degrees", defaults.get("xb_angle_center_degrees", 180.0))
    )
    angle_width = float(
        interaction.get("angle_width_degrees", defaults.get("xb_angle_width_degrees", 20.0))
    )
    if width <= 0.0 or angle_width <= 0.0:
        raise ValueError("halogen-bond distance and angle widths must be positive")
    distance_score = 1.0 / (1.0 + np.exp(np.clip((distance - cutoff) / width, -700.0, 700.0)))
    angle_score = np.exp(-0.5 * ((angle_center - angle_degrees) / angle_width) ** 2)
    return float(distance_score * angle_score * pi_score)


def noncovalent_interaction_score(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    """Evaluate any review-listed NCI using a common radial/angular kernel.

    Sigma/pi-hole interactions use ``axis_atom``, ``center`` and ``acceptor``;
    pi-surface interactions use ``donor`` and ``acceptor_ring`` (or explicit
    ``acceptor``).  Type-specific quantum parameters enter through defaults,
    while the topology contract remains shared.
    """
    if not isinstance(interaction, dict):
        raise ValueError("each noncovalent interaction must be an object")
    kind = str(interaction.get("kind", "")).strip().lower().replace("_", "-")
    aliases = {"xb": "halogen-bond", "hb": "hydrogen-bond", "pi-pi-stacking": "pi-pi"}
    kind = aliases.get(kind, kind)
    if kind not in {
        "hydrogen-bond", "alkali-bond", "alkaline-earth-bond", "regium-bond",
        "spodium-bond", "triel-bond", "tetrel-bond", "pnictogen-bond",
        "chalcogen-bond", "halogen-bond", "aerogen-bond", "cation-pi",
        "anion-pi", "lone-pair-pi", "pi-pi", "orthogonal",
    }:
        raise ValueError(f"unsupported noncovalent interaction kind: {kind}")
    if "acceptor" in interaction:
        acceptor_site = coordinates[int(interaction["acceptor"]) - index_base]
    else:
        ring = interaction.get("acceptor_ring", interaction.get("acceptor_pi_group"))
        if not isinstance(ring, list) or not ring:
            raise ValueError("a noncovalent interaction needs acceptor or acceptor_ring")
        acceptor_site = np.mean(coordinates[[int(atom) - index_base for atom in ring]], axis=0)
    donor_key = "donor" if "donor" in interaction else "center"
    if donor_key not in interaction:
        raise ValueError("a noncovalent interaction needs donor or center")
    donor = int(interaction[donor_key]) - index_base
    radial = acceptor_site - coordinates[donor]
    distance = float(np.linalg.norm(radial))
    cutoff = float(interaction.get("distance_cutoff_angstrom", defaults.get("nci_distance_cutoff_angstrom", 4.0)))
    width = float(interaction.get("distance_width_angstrom", defaults.get("nci_distance_width_angstrom", 0.35)))
    if distance <= 1.0e-12 or width <= 0.0:
        raise ValueError("noncovalent distance and width are invalid")
    radial_score = 1.0 / (1.0 + np.exp(np.clip((distance - cutoff) / width, -700.0, 700.0)))
    angular_score = 1.0
    if "axis_atom" in interaction:
        axis = coordinates[int(interaction["axis_atom"]) - index_base] - coordinates[donor]
        denominator = float(np.linalg.norm(axis) * np.linalg.norm(radial))
        if denominator <= 1.0e-14:
            return 0.0
        angle = float(np.degrees(np.arccos(np.clip(np.dot(axis, radial) / denominator, -1.0, 1.0))))
        center = float(interaction.get("angle_center_degrees", 180.0))
        angular_score = float(np.exp(-0.5 * ((center - angle) / float(interaction.get("angle_width_degrees", 25.0))) ** 2))
    return float(radial_score * angular_score)


def _bond_graph_from_pairs(
    atom_count: int,
    bonds: Sequence[Sequence[int]],
    *,
    index_base: int,
) -> tuple[frozenset[int], ...]:
    graph = [set() for _ in range(atom_count)]
    for raw in bonds:
        if len(raw) != 2:
            raise ValueError("covalent_bonds entries must contain two atom indices")
        left, right = (int(value) - index_base for value in raw)
        if left == right or min(left, right) < 0 or max(left, right) >= atom_count:
            raise ValueError("covalent_bonds contains an invalid atom index")
        graph[left].add(right)
        graph[right].add(left)
    return tuple(frozenset(neighbours) for neighbours in graph)


def _canonical_cycle(cycle: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(value) for value in cycle)
    rotations = []
    for oriented in (values, tuple(reversed(values))):
        rotations.extend(oriented[offset:] + oriented[:offset] for offset in range(len(values)))
    return min(rotations)


def _eligible_pi_cycles(
    coordinates: np.ndarray,
    elements: Sequence[str],
    graph: tuple[frozenset[int], ...],
    *,
    minimum_ring_size: int,
    maximum_ring_size: int,
) -> tuple[tuple[int, ...], ...]:
    found: set[tuple[int, ...]] = set()
    for start in range(len(graph)):
        stack: list[tuple[int, tuple[int, ...]]] = [(start, (start,))]
        while stack:
            current, path = stack.pop()
            for neighbour in sorted(graph[current], reverse=True):
                if neighbour == start:
                    if minimum_ring_size <= len(path) <= maximum_ring_size:
                        cycle = _canonical_cycle(path)
                        if _is_chordless_cycle(cycle, graph) and _is_eligible_pi_ring(
                            coordinates, elements, cycle, graph
                        ):
                            found.add(cycle)
                    continue
                if neighbour <= start or neighbour in path or len(path) >= maximum_ring_size:
                    continue
                stack.append((neighbour, (*path, neighbour)))
    return tuple(sorted(found, key=lambda value: (len(value), value)))


def _is_chordless_cycle(cycle: Sequence[int], graph: tuple[frozenset[int], ...]) -> bool:
    size = len(cycle)
    for left_index, left in enumerate(cycle):
        for right_index in range(left_index + 1, size):
            adjacent = right_index == left_index + 1 or (
                left_index == 0 and right_index == size - 1
            )
            if not adjacent and cycle[right_index] in graph[left]:
                return False
    return True


def _is_eligible_pi_ring(
    coordinates: np.ndarray,
    elements: Sequence[str],
    cycle: Sequence[int],
    graph: tuple[frozenset[int], ...],
) -> bool:
    allowed = {"C", "N", "O", "S"}
    if any(elements[index] not in allowed for index in cycle):
        return False
    if any(sum(elements[item] != "H" for item in graph[index]) > 3 for index in cycle):
        return False
    points = coordinates[list(cycle)]
    centered = points - points.mean(axis=0)
    _u, singular, _vh = np.linalg.svd(centered, full_matrices=False)
    if len(singular) < 2 or singular[1] <= 1.0e-10:
        return False
    rms_plane = float(singular[-1] / np.sqrt(len(cycle)))
    return rms_plane <= 0.20


def pi_center_hydrogen_bond_interactions(
    donor_hydrogens: object,
    acceptor_pi_groups: object,
    *,
    donor_offset: int = 0,
    acceptor_offset: int = 0,
    index_base: int = 0,
) -> list[dict[str, object]]:
    """Build soft D-H...pi definitions for alkene or aromatic pi centers."""
    try:
        donors = tuple(tuple(int(value) for value in pair) for pair in donor_hydrogens)
        pi_groups = tuple(
            tuple(int(value) for value in group) for group in acceptor_pi_groups
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "donor pairs and pi groups must contain atom indices"
        ) from exc
    if any(
        len(pair) != 2 or pair[0] == pair[1] or min(pair) < 0 for pair in donors
    ):
        raise ValueError("each donor-hydrogen pair needs two distinct non-negative atoms")
    if any(
        len(group) < 2
        or len(set(group)) != len(group)
        or min(group) < 0
        for group in pi_groups
    ):
        raise ValueError(
            "each pi acceptor needs at least two distinct non-negative atoms"
        )
    return [
        {
            "donor": donor + donor_offset + index_base,
            "hydrogen": hydrogen + donor_offset + index_base,
            "acceptor_pi_group": [
                atom + acceptor_offset + index_base for atom in group
            ],
            "index_base": index_base,
        }
        for donor, hydrogen in donors
        for group in pi_groups
    ]


def aromatic_ring_hydrogen_bond_interactions(
    donor_hydrogens: object,
    acceptor_rings: object,
    *,
    donor_offset: int = 0,
    acceptor_offset: int = 0,
    index_base: int = 0,
) -> list[dict[str, object]]:
    """Build soft D-H...pi definitions for aromatic ring centers."""
    try:
        rings = tuple(tuple(int(value) for value in ring) for ring in acceptor_rings)
    except (TypeError, ValueError) as exc:
        raise ValueError("aromatic rings must contain atom indices") from exc
    if any(len(ring) < 3 for ring in rings):
        raise ValueError("each aromatic acceptor ring needs at least three atoms")
    interactions = pi_center_hydrogen_bond_interactions(
        donor_hydrogens,
        rings,
        donor_offset=donor_offset,
        acceptor_offset=acceptor_offset,
        index_base=index_base,
    )
    for interaction in interactions:
        interaction["acceptor_ring"] = interaction.pop("acceptor_pi_group")
    return interactions


def complementary_hydrogen_bond_motifs(
    bridge_donor_hydrogens: object,
    bridge_acceptors: object,
    partner_donor_hydrogens: object,
    partner_acceptors: object,
    *,
    bridge_atoms: object,
    partner_atoms: object,
    index_base: int = 0,
    require_distinct_partner_sites: bool = True,
) -> list[dict[str, object]]:
    """Build dual-role D--H...A motifs for one bridge fragment.

    Each returned motif requires the *same* bridge fragment to donate one
    hydrogen bond to the partner and accept a second hydrogen bond from it.
    By default the donor and acceptor sites on the partner must be distinct;
    this prevents a protonated heteroatom from masquerading as both ends of a
    cooperative ring.  The bridge donor atom may also be its acceptor atom,
    which is essential for water, alcohols, amines, and analogous amphoteric
    fragments.

    All input indices use ``index_base`` and are returned unchanged.  The
    helper is topology-only and therefore reusable by any SENTINEL client.
    """

    try:
        bridge_donors = tuple(
            tuple(int(value) for value in pair)
            for pair in bridge_donor_hydrogens
        )
        bridge_acceptor_sites = tuple(int(value) for value in bridge_acceptors)
        partner_donors = tuple(
            tuple(int(value) for value in pair)
            for pair in partner_donor_hydrogens
        )
        partner_acceptor_sites = tuple(int(value) for value in partner_acceptors)
        bridge = tuple(int(value) for value in bridge_atoms)
        partner = tuple(int(value) for value in partner_atoms)
    except (TypeError, ValueError) as exc:
        raise ValueError("complementary H-bond motif indices must be integers") from exc
    if (
        not bridge
        or not partner
        or len(set(bridge)) != len(bridge)
        or len(set(partner)) != len(partner)
        or set(bridge) & set(partner)
    ):
        raise ValueError("bridge_atoms and partner_atoms must be non-empty and disjoint")
    minimum_index = int(index_base)
    if min((*bridge, *partner)) < minimum_index:
        raise ValueError("complementary H-bond motif contains an invalid atom index")
    bridge_set, partner_set = set(bridge), set(partner)
    if any(
        len(pair) != 2
        or pair[0] == pair[1]
        or not set(pair) <= bridge_set
        for pair in bridge_donors
    ):
        raise ValueError("bridge donor--hydrogen pairs must belong to bridge_atoms")
    if any(site not in bridge_set for site in bridge_acceptor_sites):
        raise ValueError("bridge acceptors must belong to bridge_atoms")
    if any(
        len(pair) != 2
        or pair[0] == pair[1]
        or not set(pair) <= partner_set
        for pair in partner_donors
    ):
        raise ValueError("partner donor--hydrogen pairs must belong to partner_atoms")
    if any(site not in partner_set for site in partner_acceptor_sites):
        raise ValueError("partner acceptors must belong to partner_atoms")

    motifs: list[dict[str, object]] = []
    for bridge_donor, bridge_hydrogen in bridge_donors:
        for bridge_acceptor in bridge_acceptor_sites:
            for partner_donor, partner_hydrogen in partner_donors:
                for partner_acceptor in partner_acceptor_sites:
                    if require_distinct_partner_sites and partner_acceptor in {
                        partner_donor,
                        partner_hydrogen,
                    }:
                        continue
                    motifs.append(
                        {
                            "bridge_atoms": list(bridge),
                            "partner_atoms": list(partner),
                            "bridge_donor_interaction": {
                                "donor": bridge_donor,
                                "hydrogen": bridge_hydrogen,
                                "acceptor": partner_acceptor,
                            },
                            "bridge_acceptor_interaction": {
                                "donor": partner_donor,
                                "hydrogen": partner_hydrogen,
                                "acceptor": bridge_acceptor,
                            },
                        }
                    )
    return motifs


def feature_objective_hartree(
    point: dict[str, Any],
    *,
    config: Mapping[str, object],
    cycle: int = 0,
) -> tuple[float, tuple[tuple[str, float, float], ...]]:
    """Evaluate named geometric features and their objective contributions."""

    raw_features = config.get("features")
    if raw_features is None:
        legacy = _legacy_hydrogen_bond_bias_hartree(point, config=config)
        return (
            legacy,
            () if legacy == 0.0 else (("hydrogen-bond-bias", 1.0, legacy),),
        )
    if not isinstance(raw_features, list):
        raise ValueError("features must be a list")
    coordinates = _point_coordinates(point)
    results: list[tuple[str, float, float, str | None]] = []
    names = set()
    for number, raw in enumerate(raw_features):
        if not isinstance(raw, dict):
            raise ValueError("each feature must be an object")
        name = str(raw.get("name", f"feature-{number}"))
        if name in names:
            raise ValueError(f"duplicate feature name: {name}")
        names.add(name)
        kind = str(raw.get("kind", "")).strip().lower().replace("_", "-")
        index_base = int(raw.get("index_base", config.get("feature_index_base", 1)))
        defaults = _interaction_defaults(raw)
        if kind in {"hydrogen-bond", "hbond", "distance", "atom-distance",
                    "coordination", "contact-number", "coordination-number"}:
            definition = dict(raw.get("interaction", raw))
            definition.setdefault("name", name)
            definition.setdefault("kind", kind)
            definition.setdefault("index_base", index_base)
            for key, default in defaults.items():
                definition.setdefault(key, default)
            value = evaluate_collective_variable(
                definition,
                coordinates,
                require_gradient=False,
            ).value
        elif kind in {
            "bifurcated-hydrogen-bond",
            "bifurcated-hbond",
            "hydrogen-bond-motif",
        }:
            value = _motif_score(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        elif kind in {
            "complementary-donor-acceptor",
            "complementary-hydrogen-bond-motif",
            "dual-role-hydrogen-bond",
            "bidirectional-hydrogen-bond",
        }:
            value = _complementary_donor_acceptor_score(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        elif kind in {
            "hydrogen-bond-network",
            "hbond-network",
            "hydrogen-bond-sum",
        }:
            raw_interactions = raw.get("interactions")
            if not isinstance(raw_interactions, list):
                raise ValueError(
                    "a hydrogen-bond network feature needs interactions"
                )
            scores = [
                _directional_interaction_score(
                    interaction, coordinates=coordinates, index_base=index_base, defaults=defaults
                )
                for interaction in raw_interactions
            ]
            aggregation = str(raw.get("aggregation", "sum")).strip().lower()
            if aggregation == "sum":
                value = float(sum(scores))
            elif not scores:
                raise ValueError(
                    "an empty hydrogen-bond network supports only sum aggregation"
                )
            elif aggregation == "mean":
                value = float(np.mean(scores))
            elif aggregation == "strongest":
                value = float(max(scores))
            else:
                raise ValueError(
                    "hydrogen-bond network aggregation must be sum, mean, "
                    "or strongest"
                )
            value = _normalize_directional_value(value, raw, len(scores))
        elif kind in {"halogen-bond", "halogen-bond-network", "xb", "xb-network"}:
            raw_interactions = raw.get("interactions")
            if not isinstance(raw_interactions, list) or not raw_interactions:
                raise ValueError("a halogen-bond feature needs interactions")
            scores = [
                halogen_bond_interaction_score(
                    interaction,
                    coordinates=coordinates,
                    index_base=index_base,
                    defaults=defaults,
                )
                for interaction in raw_interactions
            ]
            aggregation = str(raw.get("aggregation", "strongest")).strip().lower()
            if aggregation == "sum":
                value = float(sum(scores))
            elif aggregation == "mean":
                value = float(np.mean(scores))
            elif aggregation == "strongest":
                value = float(max(scores))
            else:
                raise ValueError("halogen-bond aggregation must be sum, mean, or strongest")
            value = _normalize_directional_value(value, raw, len(scores))
        elif kind in {
            "noncovalent-interaction", "noncovalent-bond", "alkali-bond",
            "alkaline-earth-bond", "regium-bond", "spodium-bond", "triel-bond",
            "tetrel-bond", "pnictogen-bond", "chalcogen-bond", "aerogen-bond",
            "cation-pi", "anion-pi", "lone-pair-pi", "pi-pi", "orthogonal",
        }:
            raw_interactions = raw.get("interactions", [raw])
            if not isinstance(raw_interactions, list) or not raw_interactions:
                raise ValueError("a noncovalent feature needs interactions")
            scores = [
                noncovalent_interaction_score(
                    {**interaction, "kind": interaction.get("kind", kind)} if isinstance(interaction, dict) else interaction,
                    coordinates=coordinates,
                    index_base=index_base,
                    defaults=defaults,
                )
                for interaction in raw_interactions
            ]
            aggregation = str(raw.get("aggregation", "strongest")).strip().lower()
            value = float(max(scores) if aggregation == "strongest" else np.mean(scores) if aggregation == "mean" else sum(scores))
            value = _normalize_directional_value(value, raw, len(scores))
        elif kind in {
            "automatic-hydrogen-pi",
            "automatic-hbond-pi",
            "hbond-pi-auto",
        }:
            interactions = _automatic_feature_interactions(raw, config, coordinates)
            if not interactions:
                value = 0.0
            else:
                scores = [
                    hydrogen_bond_interaction_score(
                        interaction,
                        coordinates=coordinates,
                        index_base=index_base,
                        defaults=defaults,
                    )
                    for interaction in interactions
                ]
                aggregation = str(raw.get("aggregation", "strongest")).strip().lower()
                if aggregation == "strongest":
                    value = float(max(scores))
                elif aggregation == "sum":
                    value = float(sum(scores))
                elif aggregation == "mean":
                    value = float(np.mean(scores))
                else:
                    raise ValueError(
                        "automatic H-bond-pi aggregation must be strongest, sum, or mean"
                    )
        elif kind in {"automatic-halogen-bond", "automatic-xb", "xb-auto"}:
            interactions = _automatic_xb_feature_interactions(raw, config, coordinates)
            if not interactions:
                value = 0.0
            else:
                scores = [
                    halogen_bond_interaction_score(
                        interaction,
                        coordinates=coordinates,
                        index_base=index_base,
                        defaults=defaults,
                    )
                    for interaction in interactions
                ]
                aggregation = str(raw.get("aggregation", "strongest")).strip().lower()
                if aggregation == "strongest":
                    value = float(max(scores))
                elif aggregation == "sum":
                    value = float(sum(scores))
                elif aggregation == "mean":
                    value = float(np.mean(scores))
                else:
                    raise ValueError("automatic XB aggregation must be strongest, sum, or mean")
        elif kind in {
            "solvent-network-penalty",
            "solvent-network-disconnection-penalty",
            "disconnected-components-penalty",
        }:
            value = _solvent_network_penalty(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
                config=config,
            )
        elif kind in {
            "solute-solvent-direct-coverage",
            "first-shell-direct-coverage",
            "solute-solvent-hydrogen-bond-coverage",
            "solute-solvent-hbond-coverage",
            "first-shell-hydrogen-bond-coverage",
        }:
            if raw.get("exclusive_group") is not None:
                raise ValueError(
                    "direct-shell coverage cannot belong to an exclusive_group"
                )
            value = _solute_solvent_direct_coverage(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        elif kind in {
            "solute-anchored-solvent-network-coverage",
            "anchored-solvent-network-coverage",
            "first-shell-network-coverage",
        }:
            if raw.get("exclusive_group") is not None:
                raise ValueError(
                    "anchored solvent-network coverage cannot belong to an "
                    "exclusive_group"
                )
            value = _anchored_solvent_network_coverage(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        elif kind in {
            "solute-bridging-solvent-chain",
            "solute-site-bridging-network",
            "doubly-anchored-solvent-chain",
        }:
            value = _solute_bridging_solvent_chain(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        elif kind in {
            "noncovalent-network-completeness",
            "solvent-network-completeness",
            "anchored-network-completeness",
            "network-topology-completeness",
        }:
            if raw.get("exclusive_group") is not None:
                raise ValueError(
                    "noncovalent network completeness cannot belong to an "
                    "exclusive_group"
                )
            value = _noncovalent_network_completeness(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        else:
            raise ValueError(f"unknown geometric feature kind: {kind}")
        if "coefficient_kcal_mol" in raw and "reward_kcal_mol" in raw:
            raise ValueError("a feature uses coefficient_kcal_mol or reward_kcal_mol, not both")
        coefficient = (
            float(raw["coefficient_kcal_mol"])
            if "coefficient_kcal_mol" in raw
            else -float(raw["reward_kcal_mol"])
            if "reward_kcal_mol" in raw
            else 0.0
            if config.get("biases") is not None
            else -1.5
        )
        contribution_kcal = coefficient * value * _schedule_factor(raw, cycle=cycle)
        per_feature_cap = raw.get("maximum_abs_contribution_kcal_mol")
        if per_feature_cap is not None:
            cap = abs(float(per_feature_cap))
            contribution_kcal = float(np.clip(contribution_kcal, -cap, cap))
        results.append(
            (
                name,
                value,
                float(contribution_kcal / KCAL_MOL_PER_HARTREE),
                None if raw.get("exclusive_group") is None else str(raw["exclusive_group"]),
            )
        )
    bias_contributions = _named_bias_contributions(
        {name: value for name, value, _contribution, _group in results},
        config=config,
        cycle=cycle,
    )
    results = [
        (
            name,
            value,
            contribution + bias_contributions.get(name, 0.0),
            group,
        )
        for name, value, contribution, group in results
    ]
    retained = []
    exclusive_groups: dict[str, tuple[str, float, float, str | None]] = {}
    for item in results:
        group = item[3]
        if group is None:
            retained.append(item)
        elif group not in exclusive_groups or item[2] < exclusive_groups[group][2]:
            exclusive_groups[group] = item
    retained.extend(exclusive_groups.values())
    total = float(sum(item[2] for item in retained))
    total_cap = config.get("maximum_total_feature_kcal_mol")
    if total_cap is not None:
        cap_hartree = abs(float(total_cap)) / KCAL_MOL_PER_HARTREE
        if abs(total) > cap_hartree and abs(total) > 0.0:
            scale = cap_hartree / abs(total)
            retained = [
                (name, value, contribution * scale, group)
                for name, value, contribution, group in retained
            ]
            total = float(sum(item[2] for item in retained))
    return total, tuple((name, value, contribution) for name, value, contribution, _ in retained)


def feature_objective_hartree_batch(
    points: Sequence[dict[str, Any]],
    *,
    config: Mapping[str, object],
    cycle: int = 0,
) -> tuple[np.ndarray, tuple[tuple[tuple[str, float, float], ...], ...]]:
    """Evaluate a population, batching fixed directional feature networks.

    H-bond, XB and the common NCI network families share one population axis.
    Configurations containing dynamic automatic detection, collective
    constraints, named biases or exclusive groups fall back to the scalar
    evaluator, preserving the complete public feature contract.
    """

    population = tuple(points)
    if not population:
        return np.empty(0, dtype=float), ()
    raw_features = config.get("features")
    directional_kinds = {
        "hydrogen-bond-network", "hbond-network", "hydrogen-bond-sum",
        "complementary-donor-acceptor", "complementary-hydrogen-bond-motif",
        "dual-role-hydrogen-bond", "bidirectional-hydrogen-bond",
        "solute-bridging-solvent-chain", "solute-site-bridging-network",
        "doubly-anchored-solvent-chain",
        "solute-anchored-solvent-network-coverage",
        "anchored-solvent-network-coverage", "first-shell-network-coverage",
        "halogen-bond", "halogen-bond-network", "xb", "xb-network",
        "noncovalent-interaction", "noncovalent-bond", "alkali-bond",
        "alkaline-earth-bond", "regium-bond", "spodium-bond", "triel-bond",
        "tetrel-bond", "pnictogen-bond", "chalcogen-bond", "aerogen-bond",
        "cation-pi", "anion-pi", "lone-pair-pi", "pi-pi", "orthogonal",
    }
    can_batch = (
        isinstance(raw_features, list)
        and not config.get("biases")
        and bool(config.get("batch_directional_features", True))
    )
    if can_batch:
        for raw in raw_features:
            if not isinstance(raw, dict):
                can_batch = False
                break
            kind = str(raw.get("kind", "")).strip().lower().replace("_", "-")
            if (
                kind not in directional_kinds
                or raw.get("exclusive_group") is not None
            ):
                can_batch = False
                break
            if kind in {
                "solute-anchored-solvent-network-coverage",
                "anchored-solvent-network-coverage",
                "first-shell-network-coverage",
            }:
                direct = raw.get("direct_interactions")
                if not isinstance(direct, list) or not all(
                    isinstance(item, dict)
                    and "donor" in item
                    and "hydrogen" in item
                    for item in direct
                ):
                    can_batch = False
                    break
    if not can_batch:
        scalar = tuple(
            feature_objective_hartree(point, config=config, cycle=cycle)
            for point in population
        )
        return (
            np.asarray([item[0] for item in scalar], dtype=float),
            tuple(item[1] for item in scalar),
        )

    coordinate_rows = tuple(_point_coordinates(point) for point in population)
    if len({row.shape for row in coordinate_rows}) != 1:
        scalar = tuple(
            feature_objective_hartree(point, config=config, cycle=cycle)
            for point in population
        )
        return (
            np.asarray([item[0] for item in scalar], dtype=float),
            tuple(item[1] for item in scalar),
        )
    coordinates = np.stack(coordinate_rows)
    feature_rows: list[tuple[str, np.ndarray, np.ndarray]] = []
    names: set[str] = set()
    assert isinstance(raw_features, list)
    for number, raw in enumerate(raw_features):
        assert isinstance(raw, dict)
        name = str(raw.get("name", f"feature-{number}"))
        if name in names:
            raise ValueError(f"duplicate feature name: {name}")
        names.add(name)
        kind = str(raw.get("kind", "")).strip().lower().replace("_", "-")
        index_base = int(raw.get("index_base", config.get("feature_index_base", 1)))
        defaults = _interaction_defaults(raw)
        if kind in {
            "complementary-donor-acceptor",
            "complementary-hydrogen-bond-motif",
            "dual-role-hydrogen-bond",
            "bidirectional-hydrogen-bond",
        }:
            values = _complementary_donor_acceptor_score_batch(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
            interaction_count = len(raw.get("motifs", ()))
            matrix = np.empty((len(coordinates), interaction_count), dtype=float)
            aggregation = str(raw.get("aggregation", "sum")).strip().lower()
        elif kind in {
            "solute-bridging-solvent-chain",
            "solute-site-bridging-network",
            "doubly-anchored-solvent-chain",
            "solute-anchored-solvent-network-coverage",
            "anchored-solvent-network-coverage",
            "first-shell-network-coverage",
        }:
            values = _solute_bridging_solvent_chain_batch(
                raw,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
            interaction_count = len(raw.get("direct_interactions", ())) + len(
                raw.get("solvent_interactions", ())
            )
            matrix = np.empty((len(coordinates), interaction_count), dtype=float)
            aggregation = str(raw.get("aggregation", "minimum")).strip().lower()
        else:
            values = None
        interactions = raw.get("interactions")
        if values is None:
            if not isinstance(interactions, list) or (
                not interactions and kind not in {
                    "hydrogen-bond-network", "hbond-network", "hydrogen-bond-sum"
                }
            ):
                raise ValueError("a directional network feature needs interactions")
            interaction_scores = []
            for interaction in interactions:
                if kind in {"hydrogen-bond-network", "hbond-network", "hydrogen-bond-sum"}:
                    interaction_kind = (
                        str(interaction.get("kind", "hydrogen-bond"))
                        .strip().lower().replace("_", "-")
                        if isinstance(interaction, dict)
                        else "hydrogen-bond"
                    )
                    scores = (
                        halogen_bond_interaction_score_batch(
                            interaction, coordinates=coordinates,
                            index_base=index_base, defaults=defaults,
                        )
                        if interaction_kind in {"halogen-bond", "xb"}
                        else hydrogen_bond_interaction_score_batch(
                            interaction, coordinates=coordinates,
                            index_base=index_base, defaults=defaults,
                        )
                    )
                elif kind in {"halogen-bond", "halogen-bond-network", "xb", "xb-network"}:
                    scores = halogen_bond_interaction_score_batch(
                        interaction, coordinates=coordinates,
                        index_base=index_base, defaults=defaults,
                    )
                else:
                    definition = (
                        {**interaction, "kind": interaction.get("kind", kind)}
                        if isinstance(interaction, dict)
                        else interaction
                    )
                    scores = noncovalent_interaction_score_batch(
                        definition, coordinates=coordinates,
                        index_base=index_base, defaults=defaults,
                    )
                interaction_scores.append(scores)
            matrix = (
                np.column_stack(interaction_scores)
                if interaction_scores
                else np.empty((len(coordinates), 0), dtype=float)
            )
            aggregation = str(
                raw.get(
                    "aggregation",
                    "sum" if kind in {
                        "hydrogen-bond-network", "hbond-network", "hydrogen-bond-sum"
                    } else "strongest",
                )
            ).strip().lower()
            if aggregation == "sum":
                values = np.zeros(len(coordinates), dtype=float)
                for scores in interaction_scores:
                    values += scores
            elif not matrix.shape[1]:
                raise ValueError("an empty directional network supports only sum aggregation")
            elif aggregation == "mean":
                values = np.mean(matrix, axis=1)
            elif aggregation == "strongest":
                values = np.max(matrix, axis=1)
            else:
                raise ValueError("directional network aggregation must be sum, mean, or strongest")
        normalization = str(raw.get("normalization", "none")).strip().lower().replace("_", "-")
        if normalization not in {"none", "raw", "mean", "per-interaction", "per-contact"}:
            raise ValueError("directional feature normalization must be none or mean")
        if normalization not in {"none", "raw"}:
            values = values / max(1, interaction_count if kind in {
                "complementary-donor-acceptor",
                "complementary-hydrogen-bond-motif",
                "dual-role-hydrogen-bond",
                "bidirectional-hydrogen-bond",
                "solute-bridging-solvent-chain",
                "solute-site-bridging-network",
                "doubly-anchored-solvent-chain",
                "solute-anchored-solvent-network-coverage",
                "anchored-solvent-network-coverage",
                "first-shell-network-coverage",
            } else matrix.shape[1])
        if "coefficient_kcal_mol" in raw and "reward_kcal_mol" in raw:
            raise ValueError("a feature uses coefficient_kcal_mol or reward_kcal_mol, not both")
        coefficient = (
            float(raw["coefficient_kcal_mol"])
            if "coefficient_kcal_mol" in raw
            else -float(raw["reward_kcal_mol"])
            if "reward_kcal_mol" in raw
            else -1.5
        )
        contributions = (
            coefficient * values * _schedule_factor(raw, cycle=cycle)
            / KCAL_MOL_PER_HARTREE
        )
        per_feature_cap = raw.get("maximum_abs_contribution_kcal_mol")
        if per_feature_cap is not None:
            cap = abs(float(per_feature_cap)) / KCAL_MOL_PER_HARTREE
            contributions = np.clip(contributions, -cap, cap)
        feature_rows.append((name, values, contributions))
    total = np.sum(
        np.vstack([row[2] for row in feature_rows]), axis=0
    ) if feature_rows else np.zeros(len(coordinates), dtype=float)
    total_cap = config.get("maximum_total_feature_kcal_mol")
    if total_cap is not None:
        cap = abs(float(total_cap)) / KCAL_MOL_PER_HARTREE
        scale = np.minimum(1.0, cap / np.maximum(np.abs(total), 1.0e-300))
        total *= scale
        feature_rows = [
            (name, values, contributions * scale)
            for name, values, contributions in feature_rows
        ]
    features = tuple(
        tuple(
            (name, float(values[index]), float(contributions[index]))
            for name, values, contributions in feature_rows
        )
        for index in range(len(coordinates))
    )
    return total, features


def _automatic_feature_interactions(
    feature: Mapping[str, object],
    config: Mapping[str, object],
    coordinates: np.ndarray,
) -> list[dict[str, object]]:
    elements = feature.get("elements", config.get("elements"))
    bonds = feature.get("covalent_bonds", config.get("covalent_bonds"))
    if (
        not isinstance(elements, Sequence)
        or isinstance(elements, (str, bytes))
        or not isinstance(bonds, Sequence)
        or isinstance(bonds, (str, bytes))
    ):
        raise ValueError(
            "automatic H-bond-pi detection needs elements and covalent_bonds"
        )
    index_base = int(feature.get("index_base", config.get("feature_index_base", 1)))
    return automatic_hydrogen_pi_interactions(
        coordinates,
        elements,
        bonds,
        index_base=index_base,
        minimum_ring_size=int(feature.get("minimum_ring_size", 5)),
        maximum_ring_size=int(feature.get("maximum_ring_size", 7)),
    )


def _normalize_directional_value(
    value: float,
    feature: Mapping[str, object],
    count: int,
) -> float:
    """Apply explicit contact-count normalization without changing defaults."""

    mode = str(feature.get("normalization", "none")).strip().lower().replace("_", "-")
    if mode in {"none", "raw"}:
        return float(value)
    if mode in {"mean", "per-interaction", "per-contact"}:
        return float(value) / max(1, int(count))
    raise ValueError("directional feature normalization must be none or mean")


def _automatic_xb_feature_interactions(
    feature: Mapping[str, object],
    config: Mapping[str, object],
    coordinates: np.ndarray,
) -> list[dict[str, object]]:
    elements = feature.get("elements", config.get("elements"))
    bonds = feature.get("covalent_bonds", config.get("covalent_bonds"))
    if (
        not isinstance(elements, Sequence)
        or isinstance(elements, (str, bytes))
        or not isinstance(bonds, Sequence)
        or isinstance(bonds, (str, bytes))
    ):
        raise ValueError("automatic XB detection needs elements and covalent_bonds")
    index_base = int(feature.get("index_base", config.get("feature_index_base", 1)))
    return automatic_halogen_bond_interactions(
        coordinates,
        elements,
        bonds,
        index_base=index_base,
    )


def _directional_interaction_score(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    if not isinstance(interaction, dict):
        raise ValueError("each directional interaction must be an object")
    kind = str(interaction.get("kind", "hydrogen-bond")).strip().lower().replace("_", "-")
    if kind in {"halogen-bond", "xb"}:
        return halogen_bond_interaction_score(
            interaction,
            coordinates=coordinates,
            index_base=index_base,
            defaults=defaults,
        )
    return hydrogen_bond_interaction_score(
        interaction,
        coordinates=coordinates,
        index_base=index_base,
        defaults=defaults,
    )


def _solvent_network_penalty(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
    config: Mapping[str, object],
) -> float:
    """Return connected-components minus one for active intermolecular links."""

    raw_fragments = feature.get("fragments")
    if raw_fragments is None:
        raw_fragments = []
        solute = feature.get("solute_atoms")
        solvents = feature.get("solvent_molecules")
        if isinstance(solute, list):
            raw_fragments.append(solute)
        if isinstance(solvents, list):
            raw_fragments.extend(solvents)
    if not isinstance(raw_fragments, list) or len(raw_fragments) < 2:
        raise ValueError("solvent-network penalty needs at least two fragments")
    atom_to_fragment: dict[int, int] = {}
    fragments: list[tuple[int, ...]] = []
    for fragment_index, raw_fragment in enumerate(raw_fragments):
        if not isinstance(raw_fragment, list) or not raw_fragment:
            raise ValueError("each solvent-network fragment must be a non-empty list")
        atoms = tuple(int(value) - index_base for value in raw_fragment)
        if len(set(atoms)) != len(atoms) or any(
            atom < 0 or atom >= len(coordinates) for atom in atoms
        ):
            raise ValueError("solvent-network fragments contain invalid atom indices")
        if any(atom in atom_to_fragment for atom in atoms):
            raise ValueError("solvent-network fragments must be disjoint")
        fragments.append(atoms)
        atom_to_fragment.update({atom: fragment_index for atom in atoms})

    parent = list(range(len(fragments)))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    interactions = feature.get("interactions", [])
    if interactions is None:
        interactions = []
    if not isinstance(interactions, list):
        raise ValueError("solvent-network interactions must be a list")
    threshold = float(feature.get("active_threshold", 0.20))
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("solvent-network active_threshold must lie in [0, 1]")
    continuous = bool(feature.get("continuous", False))
    pair_scores: dict[tuple[int, int], float] = {}
    for interaction in interactions:
        if not isinstance(interaction, dict):
            raise ValueError("each solvent-network interaction must be an object")
        kind = str(interaction.get("kind", "hydrogen-bond")).strip().lower().replace("_", "-")
        if kind in {"contact", "coordination", "distance-contact"}:
            raw_pair = interaction.get("atoms", interaction.get("pair"))
            if not isinstance(raw_pair, list) or len(raw_pair) != 2:
                raise ValueError("a solvent-network contact needs two atom indices")
            endpoints = tuple(int(value) - index_base for value in raw_pair)
            definition = dict(interaction)
            definition.update(
                {
                    "name": "solvent-network-contact",
                    "pairs": [list(raw_pair)],
                    "kind": "coordination-number",
                    "index_base": index_base,
                }
            )
            score = float(evaluate_collective_variable(definition, coordinates, require_gradient=False).value)
        elif kind in {"halogen-bond", "xb"}:
            if "acceptor" in interaction:
                endpoints = (
                    int(interaction.get("halogen", interaction.get("donor", -1))) - index_base,
                    int(interaction["acceptor"]) - index_base,
                )
            else:
                ring = interaction.get("acceptor_ring", interaction.get("acceptor_pi_group"))
                if not isinstance(ring, list) or not ring:
                    raise ValueError("a solvent-network XB needs acceptor or ring")
                endpoints = (
                    int(interaction.get("halogen", interaction.get("donor", -1))) - index_base,
                    int(ring[0]) - index_base,
                )
            score = halogen_bond_interaction_score(
                interaction,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        elif kind in {"hydrogen-bond", "hbond"}:
            if "acceptor" in interaction or "acceptor_ring" in interaction or "acceptor_pi_group" in interaction:
                if "acceptor" in interaction:
                    endpoints = (int(interaction["hydrogen"]) - index_base, int(interaction["acceptor"]) - index_base)
                else:
                    ring = interaction.get("acceptor_ring", interaction.get("acceptor_pi_group"))
                    if not isinstance(ring, list) or not ring:
                        raise ValueError("a solvent-network pi contact needs ring atoms")
                    endpoints = (int(interaction["hydrogen"]) - index_base, int(ring[0]) - index_base)
                score = hydrogen_bond_interaction_score(
                    interaction,
                    coordinates=coordinates,
                    index_base=index_base,
                    defaults=defaults,
                )
            else:
                raise ValueError("a solvent-network H-bond needs an acceptor or ring")
        else:
            raise ValueError("unsupported solvent-network interaction kind")
        if any(endpoint not in atom_to_fragment for endpoint in endpoints):
            raise ValueError("solvent-network interaction endpoint is outside fragments")
        fragment_pair = tuple(sorted((atom_to_fragment[endpoints[0]], atom_to_fragment[endpoints[1]])))
        if fragment_pair[0] == fragment_pair[1]:
            continue
        pair_scores[fragment_pair] = max(pair_scores.get(fragment_pair, 0.0), float(score))
        if not continuous and score >= threshold:
            union(atom_to_fragment[endpoints[0]], atom_to_fragment[endpoints[1]])
    if continuous:
        # Minimum spanning connectivity deficit: weak contacts are penalized
        # continuously, while the zero-contact limit is exactly N_fragments-1.
        reached = {0}
        penalty = 0.0
        while len(reached) < len(fragments):
            candidates = []
            for (left, right), score in pair_scores.items():
                if left in reached and right not in reached:
                    candidates.append((1.0 - score, right))
                elif right in reached and left not in reached:
                    candidates.append((1.0 - score, left))
            if not candidates:
                penalty += float(len(fragments) - len(reached))
                break
            cost, new_fragment = min(candidates)
            penalty += max(0.0, float(cost))
            reached.add(new_fragment)
        if str(feature.get("normalization", "none")).strip().lower().replace("_", "-") in {"per-fragment", "mean"}:
            penalty /= max(1, len(fragments) - 1)
        return float(penalty)
    value = float(len({find(index) for index in range(len(fragments))}) - 1)
    if str(feature.get("normalization", "none")).strip().lower().replace("_", "-") in {"per-fragment", "mean"}:
        value /= max(1, len(fragments) - 1)
    return value


def feature_constraint_violation(
    features: tuple[tuple[str, float, float], ...],
    *,
    config: Mapping[str, object],
) -> float:
    """Return continuous hard-constraint deficits declared by named features."""

    raw_features = config.get("features")
    if raw_features is None:
        return 0.0
    if not isinstance(raw_features, list):
        raise ValueError("features must be a list")
    values = {name: value for name, value, _contribution in features}
    violation = 0.0
    for number, raw in enumerate(raw_features):
        if not isinstance(raw, dict):
            raise ValueError("each feature must be an object")
        kind = str(raw.get("kind", "")).strip().lower().replace("_", "-")
        if kind not in {
            "solute-solvent-direct-coverage",
            "first-shell-direct-coverage",
            "solute-solvent-hydrogen-bond-coverage",
            "solute-solvent-hbond-coverage",
            "first-shell-hydrogen-bond-coverage",
            "solute-anchored-solvent-network-coverage",
            "anchored-solvent-network-coverage",
            "first-shell-network-coverage",
        }:
            continue
        name = str(raw.get("name", f"feature-{number}"))
        minimum = float(raw.get("required_minimum", 0.5))
        if not np.isfinite(minimum) or not 0.0 <= minimum <= 1.0:
            raise ValueError("direct-shell coverage required_minimum must lie in [0, 1]")
        violation += max(0.0, minimum - values[name])
    return float(violation)


def _named_bias_contributions(
    values: Mapping[str, float],
    *,
    config: Mapping[str, object],
    cycle: int,
) -> dict[str, float]:
    raw_biases = config.get("biases")
    if raw_biases is None:
        return {}
    if not isinstance(raw_biases, list):
        raise ValueError("biases must be a list")
    contributions = {name: 0.0 for name in values}
    for raw in raw_biases:
        if not isinstance(raw, dict):
            raise ValueError("each bias must be an object")
        kind = str(raw.get("kind", "")).strip().lower().replace("_", "-")
        variable = str(raw.get("variable", "")).strip()
        if variable not in values:
            raise ValueError(f"bias references an unknown collective variable: {variable}")
        value = values[variable]
        period = raw.get("period")
        factor = _schedule_factor(raw, cycle=cycle)
        if kind in {"umbrella", "harmonic-umbrella"}:
            center = float(raw["center"])
            displacement = value - center
            if period is not None:
                period_value = float(period)
                if period_value <= 0.0:
                    raise ValueError("umbrella period must be positive")
                displacement = (
                    displacement + 0.5 * period_value
                ) % period_value - 0.5 * period_value
            force_constant = float(raw["force_constant_kcal_mol"])
            if force_constant < 0.0:
                raise ValueError("umbrella force constant must be non-negative")
            energy_kcal = 0.5 * force_constant * displacement * displacement
        elif kind in {"linear", "feature"}:
            energy_kcal = float(raw["coefficient_kcal_mol"]) * value
        else:
            raise ValueError(f"unknown Monte Carlo bias kind: {kind}")
        cap = raw.get("maximum_abs_contribution_kcal_mol")
        contribution = factor * energy_kcal
        if cap is not None:
            contribution = float(np.clip(contribution, -abs(float(cap)), abs(float(cap))))
        contributions[variable] += contribution / KCAL_MOL_PER_HARTREE
    return contributions


def hydrogen_bond_interaction_score(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    """Return a smooth [0, 1] D-H...atom/pi-centre feature value."""

    if not isinstance(interaction, dict):
        raise ValueError("each hydrogen-bond interaction must be an object")
    donor_index = int(interaction["donor"]) - index_base
    hydrogen_index = int(interaction["hydrogen"]) - index_base
    if (
        donor_index == hydrogen_index
        or min(donor_index, hydrogen_index) < 0
        or max(donor_index, hydrogen_index) >= len(coordinates)
    ):
        raise ValueError("hydrogen-bond interaction contains invalid donor/hydrogen indices")
    has_atom = "acceptor" in interaction
    has_pi_group = (
        "acceptor_pi_group" in interaction or "acceptor_ring" in interaction
    )
    if (
        "acceptor_pi_group" in interaction
        and "acceptor_ring" in interaction
    ):
        raise ValueError(
            "use acceptor_pi_group or the legacy acceptor_ring alias, not both"
        )
    if has_atom == has_pi_group:
        raise ValueError(
            "use exactly one of acceptor or acceptor_pi_group"
        )
    ring_normal_score = 1.0
    if has_atom:
        acceptor_index = int(interaction["acceptor"]) - index_base
        if (
            acceptor_index < 0
            or acceptor_index >= len(coordinates)
            or acceptor_index in {donor_index, hydrogen_index}
        ):
            raise ValueError("hydrogen-bond interaction contains an invalid acceptor")
        acceptor_site = coordinates[acceptor_index]
    else:
        acceptor_site, ring_normal_score = _pi_acceptor(
            interaction,
            coordinates=coordinates,
            hydrogen_index=hydrogen_index,
            index_base=index_base,
            defaults=defaults,
        )
    donor = coordinates[donor_index]
    hydrogen = coordinates[hydrogen_index]
    distance = float(np.linalg.norm(hydrogen - acceptor_site))
    first = donor - hydrogen
    second = acceptor_site - hydrogen
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1.0e-14:
        angle_degrees = 0.0
    else:
        cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
        angle_degrees = float(np.degrees(np.arccos(cosine)))
    cutoff = float(
        interaction.get("distance_cutoff_angstrom", defaults["distance_cutoff_angstrom"])
    )
    distance_width = float(
        interaction.get("distance_width_angstrom", defaults["distance_width_angstrom"])
    )
    angle_center = float(interaction.get("angle_center_degrees", defaults["angle_center_degrees"]))
    angle_width = float(interaction.get("angle_width_degrees", defaults["angle_width_degrees"]))
    if distance_width <= 0.0 or angle_width <= 0.0:
        raise ValueError("hydrogen-bond interaction widths must be positive")
    exponent = float(np.clip((distance - cutoff) / distance_width, -700.0, 700.0))
    distance_score = 1.0 / (1.0 + np.exp(exponent))
    angle_score = np.exp(-0.5 * ((angle_center - angle_degrees) / angle_width) ** 2)
    return float(distance_score * angle_score * ring_normal_score)


def _pi_acceptor(
    interaction: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    hydrogen_index: int,
    index_base: int,
    defaults: Mapping[str, float],
) -> tuple[np.ndarray, float]:
    raw_ring = interaction.get(
        "acceptor_pi_group",
        interaction.get("acceptor_ring"),
    )
    if not isinstance(raw_ring, list) or len(raw_ring) < 2:
        raise ValueError(
            "acceptor_pi_group must contain at least two atom indices"
        )
    ring_indices = tuple(int(index) - index_base for index in raw_ring)
    if len(set(ring_indices)) != len(ring_indices) or any(
        index < 0 or index >= len(coordinates) for index in ring_indices
    ):
        raise ValueError("acceptor_pi_group contains invalid atom indices")
    ring_coordinates = coordinates[list(ring_indices)]
    center = np.mean(ring_coordinates, axis=0)
    approach = center - coordinates[hydrogen_index]
    approach_norm = float(np.linalg.norm(approach))
    if len(ring_indices) == 2:
        pi_axis = ring_coordinates[1] - ring_coordinates[0]
        pi_axis_norm = float(np.linalg.norm(pi_axis))
        if pi_axis_norm <= 1.0e-10:
            raise ValueError("two-atom pi acceptor has coincident atoms")
        normal_angle = (
            90.0
            if approach_norm <= 1.0e-14
            else float(
                np.degrees(
                    np.arcsin(
                        np.clip(
                            abs(np.dot(approach, pi_axis))
                            / (approach_norm * pi_axis_norm),
                            0.0,
                            1.0,
                        )
                    )
                )
            )
        )
    else:
        _u, singular_values, vh = np.linalg.svd(
            ring_coordinates - center,
            full_matrices=False,
        )
        if len(singular_values) < 2 or singular_values[1] <= 1.0e-10:
            raise ValueError("acceptor_ring atoms do not define a plane")
        normal_angle = (
            90.0
            if approach_norm <= 1.0e-14
            else float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            abs(np.dot(approach, vh[-1])) / approach_norm,
                            0.0,
                            1.0,
                        )
                    )
                )
            )
        )
    normal_width = float(
        interaction.get(
            "pi_normal_width_degrees",
            interaction.get(
                "ring_normal_width_degrees",
                defaults["pi_normal_width_degrees"],
            ),
        )
    )
    if normal_width <= 0.0:
        raise ValueError("pi_normal_width_degrees must be positive")
    return center, float(np.exp(-0.5 * (normal_angle / normal_width) ** 2))


def _coordinate_population(coordinates: np.ndarray) -> np.ndarray:
    population = np.asarray(coordinates, dtype=float)
    if (
        population.ndim != 3
        or population.shape[2] != 3
        or np.any(~np.isfinite(population))
    ):
        raise ValueError("coordinate population must have shape (points, atoms, 3)")
    return population


def hydrogen_bond_interaction_score_batch(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> np.ndarray:
    """Vectorized population form of :func:`hydrogen_bond_interaction_score`."""

    population = _coordinate_population(coordinates)
    if not isinstance(interaction, dict) or "acceptor" not in interaction:
        return np.asarray([
            hydrogen_bond_interaction_score(
                interaction, coordinates=row,
                index_base=index_base, defaults=defaults,
            ) for row in population
        ], dtype=float)
    donor_index = int(interaction["donor"]) - index_base
    hydrogen_index = int(interaction["hydrogen"]) - index_base
    acceptor_index = int(interaction["acceptor"]) - index_base
    if (
        len({donor_index, hydrogen_index, acceptor_index}) != 3
        or min(donor_index, hydrogen_index, acceptor_index) < 0
        or max(donor_index, hydrogen_index, acceptor_index) >= population.shape[1]
    ):
        raise ValueError("hydrogen-bond interaction contains invalid atom indices")
    cutoff = float(interaction.get(
        "distance_cutoff_angstrom", defaults["distance_cutoff_angstrom"]
    ))
    distance_width = float(interaction.get(
        "distance_width_angstrom", defaults["distance_width_angstrom"]
    ))
    angle_center = float(interaction.get(
        "angle_center_degrees", defaults["angle_center_degrees"]
    ))
    angle_width = float(interaction.get(
        "angle_width_degrees", defaults["angle_width_degrees"]
    ))
    if distance_width <= 0.0 or angle_width <= 0.0:
        raise ValueError("hydrogen-bond interaction widths must be positive")
    donor = population[:, donor_index]
    hydrogen = population[:, hydrogen_index]
    acceptor_site = population[:, acceptor_index]
    second = acceptor_site - hydrogen
    distance = np.linalg.norm(second, axis=1)
    first = donor - hydrogen
    denominator = np.linalg.norm(first, axis=1) * distance
    cosine = np.divide(
        np.einsum("ij,ij->i", first, second), denominator,
        out=np.zeros(len(population), dtype=float),
        where=denominator > 1.0e-14,
    )
    angle_degrees = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    angle_degrees[denominator <= 1.0e-14] = 0.0
    exponent = np.clip((distance - cutoff) / distance_width, -700.0, 700.0)
    distance_score = 1.0 / (1.0 + np.exp(exponent))
    angle_score = np.exp(-0.5 * ((angle_center - angle_degrees) / angle_width) ** 2)
    return distance_score * angle_score


def halogen_bond_interaction_score_batch(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> np.ndarray:
    """Vectorized population form of :func:`halogen_bond_interaction_score`."""

    population = _coordinate_population(coordinates)
    if not isinstance(interaction, dict) or "acceptor" not in interaction:
        return np.asarray([
            halogen_bond_interaction_score(
                interaction, coordinates=row,
                index_base=index_base, defaults=defaults,
            ) for row in population
        ], dtype=float)
    halogen = int(interaction.get("halogen", interaction.get("donor", -1))) - index_base
    anchor = int(interaction.get("anchor", interaction.get("sigma_hole_anchor", -1))) - index_base
    acceptor = int(interaction["acceptor"]) - index_base
    if (
        len({halogen, anchor, acceptor}) != 3
        or min(halogen, anchor, acceptor) < 0
        or max(halogen, anchor, acceptor) >= population.shape[1]
    ):
        raise ValueError("halogen-bond interaction contains invalid atom indices")
    radial = population[:, acceptor] - population[:, halogen]
    distance = np.linalg.norm(radial, axis=1)
    axis = population[:, anchor] - population[:, halogen]
    denominator = np.linalg.norm(axis, axis=1) * distance
    cosine = np.divide(
        np.einsum("ij,ij->i", axis, radial), denominator,
        out=np.zeros(len(population), dtype=float),
        where=denominator > 1.0e-14,
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    angle[denominator <= 1.0e-14] = 0.0
    cutoff = float(interaction.get(
        "distance_cutoff_angstrom", defaults.get("xb_distance_cutoff_angstrom", 3.5)
    ))
    width = float(interaction.get(
        "distance_width_angstrom", defaults.get("xb_distance_width_angstrom", 0.25)
    ))
    angle_center = float(interaction.get(
        "angle_center_degrees", defaults.get("xb_angle_center_degrees", 180.0)
    ))
    angle_width = float(interaction.get(
        "angle_width_degrees", defaults.get("xb_angle_width_degrees", 20.0)
    ))
    if width <= 0.0 or angle_width <= 0.0:
        raise ValueError("halogen-bond distance and angle widths must be positive")
    distance_score = 1.0 / (
        1.0 + np.exp(np.clip((distance - cutoff) / width, -700.0, 700.0))
    )
    angle_score = np.exp(-0.5 * ((angle_center - angle) / angle_width) ** 2)
    return distance_score * angle_score


def noncovalent_interaction_score_batch(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> np.ndarray:
    """Vectorized population form of :func:`noncovalent_interaction_score`."""

    population = _coordinate_population(coordinates)
    if not isinstance(interaction, dict):
        raise ValueError("each noncovalent interaction must be an object")
    kind = str(interaction.get("kind", "")).strip().lower().replace("_", "-")
    kind = {"xb": "halogen-bond", "hb": "hydrogen-bond", "pi-pi-stacking": "pi-pi"}.get(kind, kind)
    if kind not in {
        "hydrogen-bond", "alkali-bond", "alkaline-earth-bond", "regium-bond",
        "spodium-bond", "triel-bond", "tetrel-bond", "pnictogen-bond",
        "chalcogen-bond", "halogen-bond", "aerogen-bond", "cation-pi",
        "anion-pi", "lone-pair-pi", "pi-pi", "orthogonal",
    }:
        raise ValueError(f"unsupported noncovalent interaction kind: {kind}")
    if "acceptor" in interaction:
        acceptor = int(interaction["acceptor"]) - index_base
        if acceptor < 0 or acceptor >= population.shape[1]:
            raise ValueError("noncovalent interaction contains an invalid acceptor")
        acceptor_site = population[:, acceptor]
    else:
        ring = interaction.get("acceptor_ring", interaction.get("acceptor_pi_group"))
        if not isinstance(ring, list) or not ring:
            raise ValueError("a noncovalent interaction needs acceptor or acceptor_ring")
        indices = [int(atom) - index_base for atom in ring]
        if min(indices) < 0 or max(indices) >= population.shape[1]:
            raise ValueError("noncovalent interaction contains an invalid pi group")
        acceptor_site = np.mean(population[:, indices], axis=1)
    donor_key = "donor" if "donor" in interaction else "center"
    if donor_key not in interaction:
        raise ValueError("a noncovalent interaction needs donor or center")
    donor = int(interaction[donor_key]) - index_base
    if donor < 0 or donor >= population.shape[1]:
        raise ValueError("noncovalent interaction contains an invalid donor")
    radial = acceptor_site - population[:, donor]
    distance = np.linalg.norm(radial, axis=1)
    cutoff = float(interaction.get(
        "distance_cutoff_angstrom", defaults.get("nci_distance_cutoff_angstrom", 4.0)
    ))
    width = float(interaction.get(
        "distance_width_angstrom", defaults.get("nci_distance_width_angstrom", 0.35)
    ))
    if np.any(distance <= 1.0e-12) or width <= 0.0:
        raise ValueError("noncovalent distance and width are invalid")
    radial_score = 1.0 / (
        1.0 + np.exp(np.clip((distance - cutoff) / width, -700.0, 700.0))
    )
    if "axis_atom" not in interaction:
        return radial_score
    axis_atom = int(interaction["axis_atom"]) - index_base
    if axis_atom < 0 or axis_atom >= population.shape[1]:
        raise ValueError("noncovalent interaction contains an invalid axis atom")
    axis = population[:, axis_atom] - population[:, donor]
    denominator = np.linalg.norm(axis, axis=1) * distance
    cosine = np.divide(
        np.einsum("ij,ij->i", axis, radial), denominator,
        out=np.zeros(len(population), dtype=float),
        where=denominator > 1.0e-14,
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    angle_center = float(interaction.get("angle_center_degrees", 180.0))
    angle_width = float(interaction.get("angle_width_degrees", 25.0))
    if angle_width <= 0.0:
        raise ValueError("noncovalent angle width must be positive")
    angular = np.exp(-0.5 * ((angle_center - angle) / angle_width) ** 2)
    angular[denominator <= 1.0e-14] = 0.0
    return radial_score * angular


def _motif_score(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    interactions = feature.get("interactions")
    if not isinstance(interactions, list) or len(interactions) < 2:
        raise ValueError("a bifurcated hydrogen-bond feature needs two interactions")
    scores = np.asarray(
        [
            hydrogen_bond_interaction_score(
                interaction,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
            for interaction in interactions
        ],
        dtype=float,
    )
    combination = str(feature.get("combination", "geometric-mean")).strip().lower()
    if combination == "geometric-mean":
        return float(np.prod(scores) ** (1.0 / len(scores)))
    if combination == "minimum":
        return float(np.min(scores))
    if combination == "product":
        return float(np.prod(scores))
    raise ValueError("bifurcated feature combination must be geometric-mean, minimum, or product")


def _combined_contact_scores(
    first: np.ndarray,
    second: np.ndarray,
    combination: str,
) -> np.ndarray:
    if combination == "geometric-mean":
        return np.sqrt(np.clip(first * second, 0.0, None))
    if combination == "minimum":
        return np.minimum(first, second)
    if combination == "product":
        return first * second
    raise ValueError(
        "complementary H-bond combination must be geometric-mean, minimum, or product"
    )


def _validated_complementary_motif(
    motif: object,
    *,
    atom_count: int,
    index_base: int,
) -> tuple[tuple[int, ...], Mapping[str, object], Mapping[str, object]]:
    if not isinstance(motif, dict):
        raise ValueError("each complementary H-bond motif must be an object")
    raw_bridge = motif.get("bridge_atoms")
    raw_partner = motif.get("partner_atoms")
    if not isinstance(raw_bridge, list) or not raw_bridge:
        raise ValueError("a complementary H-bond motif needs bridge_atoms")
    if not isinstance(raw_partner, list) or not raw_partner:
        raise ValueError("a complementary H-bond motif needs partner_atoms")
    bridge = tuple(int(atom) - index_base for atom in raw_bridge)
    partner = tuple(int(atom) - index_base for atom in raw_partner)
    if (
        len(set(bridge)) != len(bridge)
        or len(set(partner)) != len(partner)
        or set(bridge) & set(partner)
        or min((*bridge, *partner)) < 0
        or max((*bridge, *partner)) >= atom_count
    ):
        raise ValueError("complementary H-bond fragments must be valid and disjoint")
    bridge_donor = motif.get("bridge_donor_interaction")
    bridge_acceptor = motif.get("bridge_acceptor_interaction")
    if not isinstance(bridge_donor, dict) or not isinstance(bridge_acceptor, dict):
        raise ValueError(
            "a complementary motif needs bridge_donor_interaction and "
            "bridge_acceptor_interaction"
        )
    bridge_set, partner_set = set(bridge), set(partner)
    donor_atom = int(bridge_donor.get("donor", -1)) - index_base
    donor_hydrogen = int(bridge_donor.get("hydrogen", -1)) - index_base
    partner_acceptor = int(bridge_donor.get("acceptor", -1)) - index_base
    partner_donor = int(bridge_acceptor.get("donor", -1)) - index_base
    partner_hydrogen = int(bridge_acceptor.get("hydrogen", -1)) - index_base
    bridge_acceptor_atom = int(bridge_acceptor.get("acceptor", -1)) - index_base
    if not {donor_atom, donor_hydrogen, bridge_acceptor_atom} <= bridge_set:
        raise ValueError("the bridge must donate and accept both motif contacts")
    if not {partner_donor, partner_hydrogen, partner_acceptor} <= partner_set:
        raise ValueError("both complementary sites must belong to the partner")
    if partner_acceptor in {partner_donor, partner_hydrogen}:
        raise ValueError("partner donor and acceptor sites must be distinct")
    return tuple(sorted(bridge)), bridge_donor, bridge_acceptor


def _aggregate_complementary_scores(
    scores_by_bridge: Mapping[tuple[int, ...], np.ndarray],
    aggregation: str,
) -> np.ndarray:
    if not scores_by_bridge:
        return np.asarray(0.0)
    bridge_scores = np.stack(tuple(scores_by_bridge.values()), axis=-1)
    if aggregation == "sum":
        return np.sum(bridge_scores, axis=-1)
    if aggregation == "mean":
        return np.mean(bridge_scores, axis=-1)
    if aggregation == "strongest":
        return np.max(bridge_scores, axis=-1)
    raise ValueError("complementary H-bond aggregation must be sum, mean, or strongest")


def _complementary_donor_acceptor_score(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    motifs = feature.get("motifs")
    if not isinstance(motifs, list):
        raise ValueError("a complementary H-bond feature needs a motifs list")
    if not motifs:
        return 0.0
    combination = str(feature.get("combination", "geometric-mean")).strip().lower()
    scores_by_bridge: dict[tuple[int, ...], list[float]] = {}
    for motif in motifs:
        bridge, bridge_donor, bridge_acceptor = _validated_complementary_motif(
            motif,
            atom_count=len(coordinates),
            index_base=index_base,
        )
        first = hydrogen_bond_interaction_score(
            bridge_donor,
            coordinates=coordinates,
            index_base=index_base,
            defaults=defaults,
        )
        second = hydrogen_bond_interaction_score(
            bridge_acceptor,
            coordinates=coordinates,
            index_base=index_base,
            defaults=defaults,
        )
        combined = float(
            _combined_contact_scores(
                np.asarray(first), np.asarray(second), combination
            )
        )
        scores_by_bridge.setdefault(bridge, []).append(combined)
    strongest_by_bridge = {
        bridge: np.asarray(max(scores)) for bridge, scores in scores_by_bridge.items()
    }
    return float(
        _aggregate_complementary_scores(
            strongest_by_bridge,
            str(feature.get("aggregation", "sum")).strip().lower(),
        )
    )


def _complementary_donor_acceptor_score_batch(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> np.ndarray:
    population = _coordinate_population(coordinates)
    motifs = feature.get("motifs")
    if not isinstance(motifs, list):
        raise ValueError("a complementary H-bond feature needs a motifs list")
    if not motifs:
        return np.zeros(len(population), dtype=float)
    combination = str(feature.get("combination", "geometric-mean")).strip().lower()
    scores_by_bridge: dict[tuple[int, ...], list[np.ndarray]] = {}
    for motif in motifs:
        bridge, bridge_donor, bridge_acceptor = _validated_complementary_motif(
            motif,
            atom_count=population.shape[1],
            index_base=index_base,
        )
        first = hydrogen_bond_interaction_score_batch(
            bridge_donor,
            coordinates=population,
            index_base=index_base,
            defaults=defaults,
        )
        second = hydrogen_bond_interaction_score_batch(
            bridge_acceptor,
            coordinates=population,
            index_base=index_base,
            defaults=defaults,
        )
        scores_by_bridge.setdefault(bridge, []).append(
            _combined_contact_scores(first, second, combination)
        )
    strongest_by_bridge = {
        bridge: np.max(np.stack(scores, axis=1), axis=1)
        for bridge, scores in scores_by_bridge.items()
    }
    return np.asarray(
        _aggregate_complementary_scores(
            strongest_by_bridge,
            str(feature.get("aggregation", "sum")).strip().lower(),
        ),
        dtype=float,
    )


def _solute_solvent_direct_coverage(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    """Return the weakest direct solute interaction coverage over solvents."""

    raw_solute = feature.get("solute_atoms")
    if not isinstance(raw_solute, list) or not raw_solute:
        raise ValueError("solute-solvent coverage needs a non-empty solute_atoms list")
    solute_atoms = {int(atom) - index_base for atom in raw_solute}
    if len(solute_atoms) != len(raw_solute) or any(
        atom < 0 or atom >= len(coordinates) for atom in solute_atoms
    ):
        raise ValueError("solute_atoms contains invalid atom indices")
    raw_molecules = feature.get("solvent_molecules")
    if not isinstance(raw_molecules, list) or not raw_molecules:
        raise ValueError("solute-solvent coverage needs solvent_molecules")
    molecule_by_atom: dict[int, int] = {}
    molecules: list[tuple[int, ...]] = []
    for molecule_index, raw_atoms in enumerate(raw_molecules):
        if not isinstance(raw_atoms, list) or not raw_atoms:
            raise ValueError("each solvent molecule needs a non-empty atom list")
        atoms = tuple(int(atom) - index_base for atom in raw_atoms)
        if len(set(atoms)) != len(atoms) or any(
            atom < 0 or atom >= len(coordinates) for atom in atoms
        ):
            raise ValueError("solvent_molecules contains invalid atom indices")
        if any(atom in molecule_by_atom for atom in atoms):
            raise ValueError("solvent molecule atom lists must be disjoint")
        if any(atom in solute_atoms for atom in atoms):
            raise ValueError("solute and solvent atom lists must be disjoint")
        molecules.append(atoms)
        molecule_by_atom.update({atom: molecule_index for atom in atoms})

    interactions = feature.get("interactions")
    if not isinstance(interactions, list) or not interactions:
        raise ValueError("solute-solvent coverage needs a non-empty interaction list")
    incident_scores: list[list[float]] = [[] for _ in molecules]
    for interaction in interactions:
        if not isinstance(interaction, dict):
            raise ValueError("each direct-shell interaction must be an object")
        interaction_kind = (
            str(
                interaction.get(
                    "kind",
                    "hydrogen-bond"
                    if "donor" in interaction or "hydrogen" in interaction
                    else "contact",
                )
            )
            .strip()
            .lower()
            .replace("_", "-")
        )
        if interaction_kind in {
            "contact",
            "coordination",
            "coordination-number",
            "distance-contact",
        }:
            raw_pair = interaction.get("atoms", interaction.get("pair"))
            if (
                not isinstance(raw_pair, list)
                or len(raw_pair) != 2
            ):
                raise ValueError("a direct contact needs two atom indices")
            left, right = (int(atom) - index_base for atom in raw_pair)
            left_is_solute = left in solute_atoms
            right_is_solute = right in solute_atoms
            if left_is_solute == right_is_solute:
                raise ValueError("direct contacts must cross the solute-solvent boundary")
            solvent_atom = right if left_is_solute else left
            if solvent_atom not in molecule_by_atom:
                raise ValueError("a direct contact solvent atom is not declared")
            definition = dict(interaction)
            definition.update(
                {
                    "name": "direct-shell-contact",
                    "kind": "coordination-number",
                    "pairs": [[left + index_base, right + index_base]],
                    "index_base": index_base,
                }
            )
            score = evaluate_collective_variable(
                definition,
                coordinates,
                require_gradient=False,
            ).value
            incident_scores[molecule_by_atom[solvent_atom]].append(score)
            continue
        if interaction_kind not in {"hydrogen-bond", "hbond"}:
            raise ValueError(
                "direct-shell interaction kind must be hydrogen-bond or contact"
            )
        donor = int(interaction["donor"]) - index_base
        hydrogen = int(interaction["hydrogen"]) - index_base
        donor_is_solute = donor in solute_atoms and hydrogen in solute_atoms
        donor_molecule = (
            molecule_by_atom.get(donor)
            if molecule_by_atom.get(donor) == molecule_by_atom.get(hydrogen)
            else None
        )
        if not donor_is_solute and donor_molecule is None:
            raise ValueError(
                "donor and hydrogen must belong to the solute or one solvent molecule"
            )
        if "acceptor" in interaction:
            acceptor_atoms = (int(interaction["acceptor"]) - index_base,)
        elif "acceptor_ring" in interaction:
            raw_ring = interaction["acceptor_ring"]
            if not isinstance(raw_ring, list) or len(raw_ring) < 3:
                raise ValueError("acceptor_ring must contain at least three atom indices")
            acceptor_atoms = tuple(int(atom) - index_base for atom in raw_ring)
        else:
            raise ValueError("use exactly one of acceptor or acceptor_ring")
        acceptor_is_solute = all(atom in solute_atoms for atom in acceptor_atoms)
        acceptor_molecules = {
            molecule_by_atom[atom]
            for atom in acceptor_atoms
            if atom in molecule_by_atom
        }
        acceptor_molecule = (
            next(iter(acceptor_molecules))
            if len(acceptor_molecules) == 1
            and all(atom in molecule_by_atom for atom in acceptor_atoms)
            else None
        )
        if not acceptor_is_solute and acceptor_molecule is None:
            raise ValueError(
                "acceptor atoms must belong to the solute or one solvent molecule"
            )
        if donor_is_solute == acceptor_is_solute:
            raise ValueError(
                "coverage interactions must be direct solute-solvent hydrogen bonds"
            )
        solvent_molecule = acceptor_molecule if donor_is_solute else donor_molecule
        assert solvent_molecule is not None
        score = hydrogen_bond_interaction_score(
            interaction,
            coordinates=coordinates,
            index_base=index_base,
            defaults=defaults,
        )
        incident_scores[solvent_molecule].append(score)
    return float(min(max(values, default=0.0) for values in incident_scores))


def _anchored_solvent_network_coverage(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    """Return weakest coverage by direct contact or a doubly anchored path."""

    raw_direct = feature.get("direct_interactions")
    if isinstance(raw_direct, list) and raw_direct and all(
        isinstance(interaction, dict)
        and "donor" in interaction
        and "hydrogen" in interaction
        for interaction in raw_direct
    ):
        return _solute_bridging_solvent_chain(
            feature,
            coordinates=coordinates,
            index_base=index_base,
            defaults=defaults,
        )

    raw_solute = feature.get("solute_atoms")
    if not isinstance(raw_solute, list) or not raw_solute:
        raise ValueError("anchored solvent-network coverage needs solute_atoms")
    solute_atoms = {int(atom) - index_base for atom in raw_solute}
    if len(solute_atoms) != len(raw_solute) or any(
        atom < 0 or atom >= len(coordinates) for atom in solute_atoms
    ):
        raise ValueError("solute_atoms contains invalid atom indices")

    raw_molecules = feature.get("solvent_molecules")
    if not isinstance(raw_molecules, list) or not raw_molecules:
        raise ValueError(
            "anchored solvent-network coverage needs solvent_molecules"
        )
    molecule_by_atom: dict[int, int] = {}
    molecules: list[tuple[int, ...]] = []
    for molecule_index, raw_atoms in enumerate(raw_molecules):
        if not isinstance(raw_atoms, list) or not raw_atoms:
            raise ValueError("each solvent molecule needs a non-empty atom list")
        atoms = tuple(int(atom) - index_base for atom in raw_atoms)
        if len(set(atoms)) != len(atoms) or any(
            atom < 0 or atom >= len(coordinates) for atom in atoms
        ):
            raise ValueError("solvent_molecules contains invalid atom indices")
        if any(atom in molecule_by_atom or atom in solute_atoms for atom in atoms):
            raise ValueError("solute and solvent molecule atom lists must be disjoint")
        molecules.append(atoms)
        molecule_by_atom.update({atom: molecule_index for atom in atoms})

    direct_scores = np.zeros(len(molecules), dtype=float)
    raw_direct = feature.get("direct_interactions")
    if not isinstance(raw_direct, list) or not raw_direct:
        raise ValueError(
            "anchored solvent-network coverage needs direct_interactions"
        )
    for interaction in raw_direct:
        left, right, score = _network_contact(
            interaction,
            coordinates=coordinates,
            index_base=index_base,
        )
        left_is_solute = left in solute_atoms
        right_is_solute = right in solute_atoms
        if left_is_solute == right_is_solute:
            raise ValueError(
                "direct_interactions must cross the solute-solvent boundary"
            )
        solvent_atom = right if left_is_solute else left
        if solvent_atom not in molecule_by_atom:
            raise ValueError("a direct interaction atom is not in a solvent molecule")
        molecule = molecule_by_atom[solvent_atom]
        direct_scores[molecule] = max(direct_scores[molecule], score)

    edge_scores: dict[tuple[int, int], float] = {}
    raw_solvent = feature.get("solvent_interactions")
    if not isinstance(raw_solvent, list):
        raise ValueError("solvent_interactions must be a list")
    for interaction in raw_solvent:
        left, right, score = _network_contact(
            interaction,
            coordinates=coordinates,
            index_base=index_base,
        )
        if left not in molecule_by_atom or right not in molecule_by_atom:
            raise ValueError(
                "solvent_interactions atoms must belong to solvent molecules"
            )
        left_molecule = molecule_by_atom[left]
        right_molecule = molecule_by_atom[right]
        if left_molecule == right_molecule:
            raise ValueError(
                "solvent_interactions must connect distinct solvent molecules"
            )
        edge = tuple(sorted((left_molecule, right_molecule)))
        edge_scores[edge] = max(edge_scores.get(edge, 0.0), score)

    coverage = direct_scores.copy()
    levels = sorted(
        {
            float(value)
            for value in (*direct_scores, *edge_scores.values())
            if value > 0.0
        },
        reverse=True,
    )
    for level in levels:
        anchors = {
            index
            for index, score in enumerate(direct_scores)
            if score >= level
        }
        if len(anchors) < 2:
            continue
        adjacency = [set() for _ in molecules]
        for (left, right), score in edge_scores.items():
            if score >= level:
                adjacency[left].add(right)
                adjacency[right].add(left)
        for molecule in range(len(molecules)):
            if coverage[molecule] >= level:
                continue
            if _has_two_anchor_paths(molecule, anchors, adjacency):
                coverage[molecule] = level
    return float(np.min(coverage))


def _noncovalent_network_completeness(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    """Score whether the solvent network is complete and solute-anchored.

    This is deliberately a soft, dimensionless Pareto descriptor.  The graph
    contains one node for the solute and one node per solvent fragment.  Direct
    solute--solvent contacts are anchors; solvent--solvent contacts extend the
    first-shell network.  The score combines the fraction of solvent molecules
    directly anchored, the fraction connected to an anchor, and (optionally)
    the fraction of requested solute anchor sites and cycle rank.  No contact
    is converted into a hard feasibility failure here, so this feature can be
    traded against energy and directional H-bond/XB objectives on the Pareto
    front.

    Interaction records accept the same H-bond/XB definitions used elsewhere
    in SENTINEL, plus ``{"kind": "contact", "atoms": [i, j]}`` records.  The
    two lists are ``direct_interactions`` (crossing the solute boundary) and
    ``solvent_interactions`` (joining two different solvent fragments).
    """

    raw_solute = feature.get("solute_atoms")
    raw_molecules = feature.get("solvent_molecules")
    if not isinstance(raw_solute, list) or not raw_solute:
        raise ValueError("network completeness needs solute_atoms")
    if not isinstance(raw_molecules, list) or not raw_molecules:
        raise ValueError("network completeness needs solvent_molecules")
    solute = {int(atom) - index_base for atom in raw_solute}
    if len(solute) != len(raw_solute) or any(
        atom < 0 or atom >= len(coordinates) for atom in solute
    ):
        raise ValueError("network completeness solute_atoms are invalid")
    molecule_by_atom: dict[int, int] = {}
    for molecule, raw_atoms in enumerate(raw_molecules):
        if not isinstance(raw_atoms, list) or not raw_atoms:
            raise ValueError("each network completeness solvent molecule needs atoms")
        atoms = tuple(int(atom) - index_base for atom in raw_atoms)
        if len(set(atoms)) != len(atoms) or any(
            atom < 0 or atom >= len(coordinates) or atom in solute
            for atom in atoms
        ) or any(atom in molecule_by_atom for atom in atoms):
            raise ValueError("network completeness fragments must be disjoint")
        molecule_by_atom.update({atom: molecule for atom in atoms})

    def endpoints(interaction: object) -> tuple[int, int, float, int | None]:
        if not isinstance(interaction, dict):
            raise ValueError("network completeness interactions must be objects")
        kind = str(interaction.get("kind", "hydrogen-bond")).strip().lower().replace("_", "-")
        if kind in {"contact", "coordination", "coordination-number", "distance-contact"}:
            raw_pair = interaction.get("atoms", interaction.get("pair"))
            if not isinstance(raw_pair, list) or len(raw_pair) != 2:
                raise ValueError("a network completeness contact needs two atoms")
            left, right = (int(atom) - index_base for atom in raw_pair)
            definition = dict(interaction)
            definition.update({
                "name": "network-completeness-contact",
                "kind": "coordination-number",
                "pairs": [[left + index_base, right + index_base]],
                "index_base": index_base,
            })
            score = evaluate_collective_variable(
                definition, coordinates, require_gradient=False
            ).value
            return left, right, float(score), None
        if kind in {"hydrogen-bond", "hbond"}:
            if "donor" not in interaction or "hydrogen" not in interaction:
                raise ValueError("a network H-bond needs donor and hydrogen")
            left = int(interaction["donor"]) - index_base
            acceptor = interaction.get("acceptor")
            if acceptor is None:
                group = interaction.get("acceptor_ring", interaction.get("acceptor_pi_group"))
                if not isinstance(group, list) or not group:
                    raise ValueError("a network H-bond needs an acceptor or pi group")
                right = int(group[0]) - index_base
                site = right
            else:
                right = int(acceptor) - index_base
                site = right
            score = hydrogen_bond_interaction_score(
                interaction, coordinates=coordinates, index_base=index_base, defaults=defaults
            )
            return left, right, float(score), site
        if kind in {"halogen-bond", "xb"}:
            left = int(interaction.get("halogen", interaction.get("donor", -1))) - index_base
            acceptor = interaction.get("acceptor")
            if acceptor is None:
                group = interaction.get("acceptor_ring", interaction.get("acceptor_pi_group"))
                if not isinstance(group, list) or not group:
                    raise ValueError("a network XB needs an acceptor or pi group")
                right = int(group[0]) - index_base
            else:
                right = int(acceptor) - index_base
            score = halogen_bond_interaction_score(
                interaction, coordinates=coordinates, index_base=index_base, defaults=defaults
            )
            return left, right, float(score), right
        raise ValueError(f"unsupported network completeness interaction kind: {kind}")

    direct = feature.get("direct_interactions", [])
    solvent_edges = feature.get("solvent_interactions", [])
    if not isinstance(direct, list) or not isinstance(solvent_edges, list):
        raise ValueError("network completeness interaction lists must be lists")
    molecule_count = len(raw_molecules)
    active_threshold = float(feature.get("active_threshold", 0.20))
    if not np.isfinite(active_threshold) or not 0.0 <= active_threshold < 1.0:
        raise ValueError("network completeness active_threshold must lie in [0, 1)")

    def effective_strength(score: float) -> float:
        # Directional/contact kernels have positive numerical tails.  They are
        # retained as a soft strength only above the declared topological
        # activation threshold; distant tails must not create graph edges.
        if score <= active_threshold:
            return 0.0
        return float(min(1.0, (score - active_threshold) / (1.0 - active_threshold)))

    direct_strength = np.zeros(molecule_count, dtype=float)
    raw_prior = feature.get("anchor_prior_weights")
    if raw_prior is None:
        anchor_priors = np.ones(molecule_count, dtype=float)
    else:
        if not isinstance(raw_prior, list) or len(raw_prior) != molecule_count:
            raise ValueError("anchor_prior_weights must match solvent_molecules")
        anchor_priors = np.asarray(raw_prior, dtype=float)
        if np.any(~np.isfinite(anchor_priors)) or np.any(anchor_priors < 0.0):
            raise ValueError("anchor_prior_weights must be finite and non-negative")
        anchor_priors = np.minimum(anchor_priors, 1.0)
    direct_sites: set[int] = set()
    edge_strength: dict[tuple[int, int], float] = {}
    for interaction in direct:
        left, right, score, site = endpoints(interaction)
        left_solute, right_solute = left in solute, right in solute
        if left_solute == right_solute:
            raise ValueError("direct network interactions must cross solute and solvent")
        solvent_atom = right if left_solute else left
        molecule = molecule_by_atom.get(solvent_atom)
        if molecule is None:
            raise ValueError("direct network interaction is outside solvent fragments")
        strength = effective_strength(score)
        direct_strength[molecule] = max(
            direct_strength[molecule], strength * anchor_priors[molecule]
        )
        if strength > 0.0:
            solute_atom = left if left_solute else right
            direct_sites.add(site if site is not None and site in solute else solute_atom)
    for interaction in solvent_edges:
        left, right, score, _site = endpoints(interaction)
        left_molecule, right_molecule = molecule_by_atom.get(left), molecule_by_atom.get(right)
        if left_molecule is None or right_molecule is None:
            raise ValueError("solvent network interactions must join solvent fragments")
        if left_molecule == right_molecule:
            continue
        edge = tuple(sorted((left_molecule, right_molecule)))
        edge_strength[edge] = max(edge_strength.get(edge, 0.0), effective_strength(score))

    adjacency = [set() for _ in range(molecule_count + 1)]
    solute_node = molecule_count
    for molecule, score in enumerate(direct_strength):
        if score > 0.0:
            adjacency[molecule].add(solute_node)
            adjacency[solute_node].add(molecule)
    for (left, right), score in edge_strength.items():
        if score > 0.0:
            adjacency[left].add(right)
            adjacency[right].add(left)
    seen = {solute_node}
    stack = [solute_node]
    while stack:
        node = stack.pop()
        for neighbor in adjacency[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    connected_fraction = float(sum(node in seen for node in range(molecule_count)) / molecule_count)
    target_anchors = max(1, int(feature.get("target_direct_anchors", 2)))
    anchor_fraction = float(min(1.0, np.count_nonzero(direct_strength) / target_anchors))
    target_sites = max(1, int(feature.get("target_anchor_sites", target_anchors)))
    site_fraction = float(min(1.0, len(direct_sites) / target_sites))
    vertices = molecule_count + 1
    edges = sum(1 for score in direct_strength if score > 0.0) + sum(
        1 for score in edge_strength.values() if score > 0.0
    )
    components = 0
    visited: set[int] = set()
    for node in range(vertices):
        if node in visited:
            continue
        components += 1
        todo = [node]
        visited.add(node)
        while todo:
            current = todo.pop()
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    todo.append(neighbor)
    cycle_rank = max(0, edges - vertices + components)
    target_cycles = max(0, int(feature.get("target_cycle_rank", 0)))
    cycle_fraction = float(min(1.0, cycle_rank / target_cycles)) if target_cycles else 0.0
    weights = np.asarray([
        float(feature.get("anchor_weight", 0.35)),
        float(feature.get("connectivity_weight", 0.35)),
        float(feature.get("site_weight", 0.20)),
        float(feature.get("cycle_weight", 0.10)) if target_cycles else 0.0,
    ], dtype=float)
    values = np.asarray([anchor_fraction, connected_fraction, site_fraction, cycle_fraction])
    if np.any(weights < 0.0) or not np.isfinite(weights).all() or weights.sum() <= 0.0:
        raise ValueError("network completeness weights must be finite and non-negative")
    return float(np.clip(np.dot(weights, values) / weights.sum(), 0.0, 1.0))


def _acceptor_atom_indices(
    interaction: Mapping[str, object],
    *,
    index_base: int,
) -> tuple[int, ...]:
    if "acceptor" in interaction:
        return (int(interaction["acceptor"]) - index_base,)
    raw_group = interaction.get(
        "acceptor_pi_group", interaction.get("acceptor_ring")
    )
    if not isinstance(raw_group, list) or len(raw_group) < 2:
        raise ValueError("a chain H-bond needs an atomic or pi acceptor")
    return tuple(int(atom) - index_base for atom in raw_group)


def _bridging_chain_topology(
    feature: Mapping[str, object],
    *,
    atom_count: int,
    index_base: int,
) -> tuple[
    tuple[tuple[Mapping[str, object], int, frozenset[int]], ...],
    tuple[tuple[Mapping[str, object], tuple[int, int]], ...],
    int,
]:
    raw_solute = feature.get("solute_atoms")
    raw_molecules = feature.get("solvent_molecules")
    if not isinstance(raw_solute, list) or not raw_solute:
        raise ValueError("a bridging solvent chain needs solute_atoms")
    if not isinstance(raw_molecules, list) or not raw_molecules:
        raise ValueError("a bridging solvent chain needs solvent_molecules")
    solute = {int(atom) - index_base for atom in raw_solute}
    if len(solute) != len(raw_solute) or min(solute) < 0 or max(solute) >= atom_count:
        raise ValueError("bridging-chain solute_atoms are invalid")
    molecule_by_atom: dict[int, int] = {}
    for molecule, raw_atoms in enumerate(raw_molecules):
        if not isinstance(raw_atoms, list) or not raw_atoms:
            raise ValueError("each bridging-chain solvent molecule needs atoms")
        atoms = tuple(int(atom) - index_base for atom in raw_atoms)
        if (
            len(set(atoms)) != len(atoms)
            or min(atoms) < 0
            or max(atoms) >= atom_count
            or any(atom in solute or atom in molecule_by_atom for atom in atoms)
        ):
            raise ValueError("bridging-chain fragment atom lists must be disjoint")
        molecule_by_atom.update({atom: molecule for atom in atoms})

    raw_direct = feature.get("direct_interactions")
    raw_solvent = feature.get("solvent_interactions")
    if not isinstance(raw_direct, list) or not raw_direct:
        raise ValueError("a bridging solvent chain needs direct_interactions")
    if not isinstance(raw_solvent, list):
        raise ValueError("bridging-chain solvent_interactions must be a list")
    direct: list[tuple[Mapping[str, object], int, frozenset[int]]] = []
    for interaction in raw_direct:
        if not isinstance(interaction, dict):
            raise ValueError("each bridging-chain interaction must be an object")
        donor = int(interaction.get("donor", -1)) - index_base
        hydrogen = int(interaction.get("hydrogen", -1)) - index_base
        acceptors = _acceptor_atom_indices(interaction, index_base=index_base)
        donor_is_solute = {donor, hydrogen} <= solute
        acceptor_is_solute = set(acceptors) <= solute
        if donor_is_solute == acceptor_is_solute:
            raise ValueError("direct chain interactions must cross solute and solvent")
        if donor_is_solute:
            solvent_ids = {molecule_by_atom.get(atom) for atom in acceptors}
            site = frozenset((donor,))
        else:
            solvent_ids = {molecule_by_atom.get(donor), molecule_by_atom.get(hydrogen)}
            site = frozenset(acceptors)
        if None in solvent_ids or len(solvent_ids) != 1:
            raise ValueError("each direct chain contact must involve one solvent molecule")
        direct.append((interaction, int(next(iter(solvent_ids))), site))

    solvent_edges: list[tuple[Mapping[str, object], tuple[int, int]]] = []
    for interaction in raw_solvent:
        if not isinstance(interaction, dict):
            raise ValueError("each bridging-chain interaction must be an object")
        donor = int(interaction.get("donor", -1)) - index_base
        hydrogen = int(interaction.get("hydrogen", -1)) - index_base
        acceptors = _acceptor_atom_indices(interaction, index_base=index_base)
        donor_ids = {molecule_by_atom.get(donor), molecule_by_atom.get(hydrogen)}
        acceptor_ids = {molecule_by_atom.get(atom) for atom in acceptors}
        if (
            None in donor_ids
            or None in acceptor_ids
            or len(donor_ids) != 1
            or len(acceptor_ids) != 1
        ):
            raise ValueError("a solvent-chain contact must join two solvent molecules")
        left = int(next(iter(donor_ids)))
        right = int(next(iter(acceptor_ids)))
        if left == right:
            raise ValueError("a solvent-chain contact cannot be intramolecular")
        solvent_edges.append((interaction, tuple(sorted((left, right)))))
    return tuple(direct), tuple(solvent_edges), len(raw_molecules)


def _sites_are_distinct(left: frozenset[int], right: frozenset[int]) -> bool:
    return bool(left and right and left.isdisjoint(right))


def _node_between_distinct_site_anchors(
    source: int,
    site_labels: Sequence[set[frozenset[int]]],
    adjacency: Sequence[set[int]],
) -> bool:
    own = set(site_labels[source])
    own_sites = tuple(own)
    if any(
        _sites_are_distinct(left, right)
        for number, left in enumerate(own_sites)
        for right in own_sites[number + 1 :]
    ):
        return True
    visited = {source}
    branch_labels: list[set[frozenset[int]]] = []
    for neighbor in adjacency[source]:
        if neighbor in visited:
            continue
        stack = [neighbor]
        visited.add(neighbor)
        labels: set[frozenset[int]] = set()
        while stack:
            node = stack.pop()
            labels.update(site_labels[node])
            for adjacent in adjacency[node]:
                if adjacent not in visited and adjacent != source:
                    visited.add(adjacent)
                    stack.append(adjacent)
        if labels:
            branch_labels.append(labels)
    sources = ([own] if own else []) + branch_labels
    return any(
        _sites_are_distinct(left, right)
        for left_source, left_labels in enumerate(sources)
        for right_labels in sources[left_source + 1 :]
        for left in left_labels
        for right in right_labels
    )


def _bridging_chain_value_from_scores(
    direct_records: Sequence[tuple[int, frozenset[int], float]],
    edge_records: Sequence[tuple[tuple[int, int], float]],
    *,
    molecule_count: int,
    aggregation: str,
) -> float:
    direct: dict[tuple[int, frozenset[int]], float] = {}
    for molecule, site, score in direct_records:
        key = (molecule, site)
        direct[key] = max(direct.get(key, 0.0), float(score))
    edges: dict[tuple[int, int], float] = {}
    for edge, score in edge_records:
        edges[edge] = max(edges.get(edge, 0.0), float(score))
    levels = sorted(
        {score for score in (*direct.values(), *edges.values()) if score > 0.0},
        reverse=True,
    )
    coverage = np.zeros(molecule_count, dtype=float)
    for level in levels:
        labels = [set() for _ in range(molecule_count)]
        for (molecule, site), score in direct.items():
            if score >= level:
                labels[molecule].add(site)
        adjacency = [set() for _ in range(molecule_count)]
        for (left, right), score in edges.items():
            if score >= level:
                adjacency[left].add(right)
                adjacency[right].add(left)
        for molecule in range(molecule_count):
            if coverage[molecule] == 0.0 and _node_between_distinct_site_anchors(
                molecule, labels, adjacency
            ):
                coverage[molecule] = level
    if aggregation in {"minimum", "coverage", "weakest"}:
        return float(np.min(coverage))
    if aggregation == "mean":
        return float(np.mean(coverage))
    if aggregation == "sum":
        return float(np.sum(coverage))
    if aggregation == "strongest":
        return float(np.max(coverage))
    raise ValueError(
        "bridging-chain aggregation must be minimum, mean, sum, or strongest"
    )


def _solute_bridging_solvent_chain(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> float:
    direct, edges, molecule_count = _bridging_chain_topology(
        feature, atom_count=len(coordinates), index_base=index_base
    )
    direct_scores = [
        (
            molecule,
            site,
            hydrogen_bond_interaction_score(
                interaction,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            ),
        )
        for interaction, molecule, site in direct
    ]
    edge_scores = [
        (
            edge,
            hydrogen_bond_interaction_score(
                interaction,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            ),
        )
        for interaction, edge in edges
    ]
    return _bridging_chain_value_from_scores(
        direct_scores,
        edge_scores,
        molecule_count=molecule_count,
        aggregation=str(feature.get("aggregation", "minimum")).strip().lower(),
    )


def _solute_bridging_solvent_chain_batch(
    feature: Mapping[str, object],
    *,
    coordinates: np.ndarray,
    index_base: int,
    defaults: Mapping[str, float],
) -> np.ndarray:
    population = _coordinate_population(coordinates)
    direct, edges, molecule_count = _bridging_chain_topology(
        feature, atom_count=population.shape[1], index_base=index_base
    )
    direct_values = [
        hydrogen_bond_interaction_score_batch(
            interaction,
            coordinates=population,
            index_base=index_base,
            defaults=defaults,
        )
        for interaction, _molecule, _site in direct
    ]
    edge_values = [
        hydrogen_bond_interaction_score_batch(
            interaction,
            coordinates=population,
            index_base=index_base,
            defaults=defaults,
        )
        for interaction, _edge in edges
    ]
    aggregation = str(feature.get("aggregation", "minimum")).strip().lower()
    return np.asarray(
        [
            _bridging_chain_value_from_scores(
                [
                    (molecule, site, values[point])
                    for values, (_interaction, molecule, site) in zip(
                        direct_values, direct, strict=True
                    )
                ],
                [
                    (edge, values[point])
                    for values, (_interaction, edge) in zip(
                        edge_values, edges, strict=True
                    )
                ],
                molecule_count=molecule_count,
                aggregation=aggregation,
            )
            for point in range(len(population))
        ],
        dtype=float,
    )


def _network_contact(
    interaction: object,
    *,
    coordinates: np.ndarray,
    index_base: int,
) -> tuple[int, int, float]:
    if not isinstance(interaction, dict):
        raise ValueError("each solvent-network interaction must be an object")
    kind = str(interaction.get("kind", "coordination")).lower().replace("_", "-")
    if kind not in {
        "contact",
        "coordination",
        "coordination-number",
        "distance-contact",
    }:
        raise ValueError(
            "solvent-network interactions must use contact or coordination"
        )
    raw_pair = interaction.get("atoms", interaction.get("pair"))
    if not isinstance(raw_pair, list) or len(raw_pair) != 2:
        raise ValueError("a solvent-network contact needs two atom indices")
    left, right = (int(atom) - index_base for atom in raw_pair)
    if (
        left == right
        or min(left, right) < 0
        or max(left, right) >= len(coordinates)
    ):
        raise ValueError("a solvent-network contact has invalid atom indices")
    definition = dict(interaction)
    definition.update(
        {
            "name": "solvent-network-contact",
            "kind": "coordination-number",
            "pairs": [[left + index_base, right + index_base]],
            "index_base": index_base,
        }
    )
    score = evaluate_collective_variable(
        definition,
        coordinates,
        require_gradient=False,
    ).value
    return left, right, float(score)


def _has_two_anchor_paths(
    source: int,
    anchors: set[int],
    adjacency: list[set[int]],
) -> bool:
    """Test for two internally vertex-disjoint paths to distinct anchors."""

    if source in anchors:
        return True
    count = len(adjacency)
    sink = 2 * count
    residual: list[dict[int, int]] = [dict() for _ in range(sink + 1)]

    def add_edge(left: int, right: int, capacity: int) -> None:
        residual[left][right] = residual[left].get(right, 0) + capacity
        residual[right].setdefault(left, 0)

    for vertex in range(count):
        capacity = 2 if vertex == source else 1
        add_edge(2 * vertex, 2 * vertex + 1, capacity)
    for left, neighbors in enumerate(adjacency):
        for right in neighbors:
            if left < right:
                add_edge(2 * left + 1, 2 * right, 2)
                add_edge(2 * right + 1, 2 * left, 2)
    for anchor in anchors:
        add_edge(2 * anchor + 1, sink, 1)

    flow = 0
    start = 2 * source + 1
    while flow < 2:
        parent = [-1] * len(residual)
        parent[start] = start
        queue = [start]
        for vertex in queue:
            for neighbor, capacity in residual[vertex].items():
                if capacity > 0 and parent[neighbor] < 0:
                    parent[neighbor] = vertex
                    queue.append(neighbor)
            if parent[sink] >= 0:
                break
        if parent[sink] < 0:
            break
        vertex = sink
        while vertex != start:
            previous = parent[vertex]
            residual[previous][vertex] -= 1
            residual[vertex][previous] = residual[vertex].get(previous, 0) + 1
            vertex = previous
        flow += 1
    return flow >= 2


def _interaction_defaults(config: Mapping[str, object]) -> dict[str, float]:
    pi_normal_width = float(
        config.get(
            "pi_normal_width_degrees",
            config.get("ring_normal_width_degrees", 30.0),
        )
    )
    return {
        "distance_cutoff_angstrom": float(config.get("distance_cutoff_angstrom", 2.5)),
        "distance_width_angstrom": float(config.get("distance_width_angstrom", 0.2)),
        "angle_center_degrees": float(config.get("angle_center_degrees", 180.0)),
        "angle_width_degrees": float(config.get("angle_width_degrees", 25.0)),
        "ring_normal_width_degrees": float(config.get("ring_normal_width_degrees", 30.0)),
        "pi_normal_width_degrees": pi_normal_width,
        "xb_distance_cutoff_angstrom": float(config.get("xb_distance_cutoff_angstrom", 3.5)),
        "xb_distance_width_angstrom": float(config.get("xb_distance_width_angstrom", 0.25)),
        "xb_angle_center_degrees": float(config.get("xb_angle_center_degrees", 180.0)),
        "xb_angle_width_degrees": float(config.get("xb_angle_width_degrees", 20.0)),
    }


def _schedule_factor(feature: Mapping[str, object], *, cycle: int) -> float:
    raw = feature.get("schedule")
    if raw is None:
        return 1.0
    if not isinstance(raw, dict):
        raise ValueError("feature schedule must be an object")
    start = int(raw.get("start_cycle", 0))
    ramp = int(raw.get("ramp_cycles", 0))
    end = raw.get("end_cycle")
    anneal = int(raw.get("anneal_cycles", 0))
    if start < 0 or ramp < 0 or anneal < 0:
        raise ValueError("feature schedule cycles must be non-negative")
    if end is not None and int(end) < start:
        raise ValueError("feature schedule end_cycle precedes start_cycle")
    if cycle < start or (end is not None and cycle > int(end)):
        return 0.0
    factor = 1.0 if ramp == 0 else float(np.clip((cycle - start + 1) / ramp, 0.0, 1.0))
    if anneal:
        anneal_start = int(
            raw.get(
                "anneal_start_cycle",
                (int(end) - anneal + 1) if end is not None else start + ramp,
            )
        )
        if cycle >= anneal_start:
            factor *= float(np.clip(1.0 - (cycle - anneal_start + 1) / anneal, 0.0, 1.0))
    return factor


def _point_coordinates(point: Mapping[str, object]) -> np.ndarray:
    cartesian = point.get("cartesian", {})
    coordinates = cartesian.get("coordinates_angstrom") if isinstance(cartesian, dict) else None
    if not isinstance(coordinates, list):
        raise ValueError("geometric features need Cartesian coordinates from LINK")
    result = np.asarray(coordinates, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError("invalid Cartesian coordinates for geometric features")
    return result


def _legacy_hydrogen_bond_bias_hartree(
    point: Mapping[str, object],
    *,
    config: Mapping[str, object],
) -> float:
    raw = config.get("hydrogen_bond_bias")
    if raw is None:
        return 0.0
    if not isinstance(raw, dict):
        raise ValueError("hydrogen_bond_bias must be an object")
    pairs = raw.get("pairs", [])
    motifs = raw.get("motifs", [])
    if not isinstance(pairs, list) or not isinstance(motifs, list) or not (pairs or motifs):
        raise ValueError("hydrogen_bond_bias needs pairs and/or motifs")
    coordinates = _point_coordinates(point)
    index_base = int(raw.get("index_base", 1))
    default_strength = float(raw.get("strength_kcal_mol", 2.0))
    defaults = _interaction_defaults(raw)
    contributions = [
        -float(pair.get("strength_kcal_mol", default_strength))
        * hydrogen_bond_interaction_score(
            pair,
            coordinates=coordinates,
            index_base=index_base,
            defaults=defaults,
        )
        for pair in pairs
        if isinstance(pair, dict)
    ]
    for motif in motifs:
        if not isinstance(motif, dict):
            raise ValueError("each hydrogen-bond motif must be an object")
        contributions.append(
            -float(motif.get("strength_kcal_mol", default_strength))
            * _motif_score(
                motif,
                coordinates=coordinates,
                index_base=index_base,
                defaults=defaults,
            )
        )
    aggregation = str(raw.get("aggregation", "strongest")).strip().lower()
    if aggregation == "strongest":
        result = min(contributions)
    elif aggregation == "sum":
        result = sum(contributions)
    else:
        raise ValueError("hydrogen_bond_bias aggregation must be strongest or sum")
    return float(result / KCAL_MOL_PER_HARTREE)
