"""A compact PaiNN-inspired internal-coordinate refiner.

The model uses scalar and vector atom channels. Every coordinate update is a
linear combination of equivariant vectors multiplied by invariant scalar gates,
so rotation/reflection equivariance is preserved by construction.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class RadialBasis(nn.Module):
    def __init__(self, n_basis: int, cutoff: float) -> None:
        super().__init__()
        self.cutoff = cutoff
        centers = torch.linspace(0.0, cutoff, n_basis)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / float((centers[1] - centers[0]) ** 2)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        rbf = torch.exp(-self.gamma * (distances.unsqueeze(-1) - self.centers) ** 2)
        envelope = 0.5 * (torch.cos(math.pi * distances / self.cutoff) + 1.0)
        envelope = torch.where(distances < self.cutoff, envelope, torch.zeros_like(envelope))
        return rbf * envelope.unsqueeze(-1)


class VectorLinear(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, channels))
        nn.init.orthogonal_(self.weight)

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nhc,hk->nkc", vectors, self.weight)


class PaiNNBlock(nn.Module):
    def __init__(
        self, hidden: int, n_rbf: int, dropout: float, edge_feature_size: int = 6
    ) -> None:
        super().__init__()
        self.node_projection = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden))
        self.filter_network = nn.Sequential(
            nn.Linear(n_rbf + edge_feature_size, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 * hidden),
        )
        self.u_projection = VectorLinear(hidden)
        self.v_projection = VectorLinear(hidden)
        self.scalar_update = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)
        )
        self.vector_gate = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        scalars: torch.Tensor,
        vectors: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        directions: torch.Tensor,
        radial: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        filters = self.filter_network(torch.cat((radial, edge_features), dim=-1))
        messages = self.node_projection(scalars)[senders] * filters
        scalar_message, vector_gate, direction_gate = messages.chunk(3, dim=-1)
        vector_message = (
            vector_gate.unsqueeze(-1) * vectors[senders]
            + direction_gate.unsqueeze(-1) * directions.unsqueeze(1)
        )
        ds = torch.zeros_like(scalars).index_add(0, receivers, scalar_message)
        dv = torch.zeros_like(vectors).index_add(0, receivers, vector_message)
        scalars = scalars + ds
        vectors = vectors + dv

        u = self.u_projection(vectors)
        v = self.v_projection(vectors)
        v_norm = torch.sqrt(torch.clamp((v * v).sum(dim=-1), min=1e-12))
        invariant = torch.cat((scalars, v_norm), dim=-1)
        scalars = self.norm(scalars + self.scalar_update(invariant))
        vectors = vectors + self.vector_gate(invariant).unsqueeze(-1) * u
        return scalars, vectors


class TripletBlock(nn.Module):
    """Permutation-invariant scalar messages over valence-angle triplets."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(3 * hidden + 5, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2 * hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        scalars: torch.Tensor,
        coordinates: torch.Tensor,
        angles: torch.Tensor,
        order_matrix: torch.Tensor,
        cutoff: float,
    ) -> torch.Tensor:
        if not angles.numel():
            return scalars
        left, center, right = angles[:, 0], angles[:, 1], angles[:, 2]
        left_vector = coordinates[left] - coordinates[center]
        right_vector = coordinates[right] - coordinates[center]
        left_distance = torch.linalg.vector_norm(left_vector, dim=-1)
        right_distance = torch.linalg.vector_norm(right_vector, dim=-1)
        cosine = torch.nn.functional.cosine_similarity(
            left_vector, right_vector, dim=-1
        )
        left_order = order_matrix[center, left]
        right_order = order_matrix[center, right]
        geometry = torch.stack(
            (
                cosine,
                (left_distance + right_distance) / cutoff,
                (left_distance - right_distance).abs() / cutoff,
                left_order + right_order,
                (left_order - right_order).abs(),
            ),
            dim=-1,
        )
        invariant = torch.cat(
            (
                scalars[center],
                scalars[left] + scalars[right],
                (scalars[left] - scalars[right]).abs(),
                geometry,
            ),
            dim=-1,
        )
        center_message, endpoint_message = self.message(invariant).chunk(2, dim=-1)
        update = torch.zeros_like(scalars)
        update.index_add_(0, center, center_message)
        update.index_add_(0, left, endpoint_message)
        update.index_add_(0, right, endpoint_message)
        count = torch.zeros(
            (scalars.shape[0], 1), dtype=scalars.dtype, device=scalars.device
        )
        ones = torch.ones((angles.shape[0], 1), dtype=scalars.dtype, device=scalars.device)
        count.index_add_(0, center, ones)
        count.index_add_(0, left, ones)
        count.index_add_(0, right, ones)
        return self.norm(scalars + update / count.clamp_min(1.0))


def torsion_cosine(coordinates: torch.Tensor, quartets: torch.Tensor) -> torch.Tensor:
    """Reflection-invariant cosine of each 1-4 dihedral angle."""
    first, second, third, fourth = quartets.unbind(dim=1)
    b1 = coordinates[second] - coordinates[first]
    b2 = coordinates[third] - coordinates[second]
    b3 = coordinates[fourth] - coordinates[third]
    normal_left = torch.linalg.cross(b1, b2, dim=-1)
    normal_right = torch.linalg.cross(b2, b3, dim=-1)
    return torch.nn.functional.cosine_similarity(normal_left, normal_right, dim=-1)


def stable_plane_features(coordinates: torch.Tensor, quartets: torch.Tensor,
                          sine_tolerance: float = 1e-3,
                          legacy_missing_marker: bool = False) -> torch.Tensor:
    """Three reflection-even plane features, suppressed for undefined planes.

    Input must retain the original float64 source geometry. Unit bond vectors
    make reliability dimensionless. A smoothstep transition over [tol,2*tol]
    weights ALL three orientation-dependent terms. For pretrained weights,
    legacy_missing_marker retains the historical missing-plane code (0,-1,0)
    rather than (0,0,0); this is a descriptor convention, not a physical angle.
    """
    if coordinates.dtype != torch.float64:
        raise ValueError('Stable plane features require original float64 coordinates')
    if not 0 < sine_tolerance < .5:
        raise ValueError('Plane sine tolerance must be between0 and0.5')
    if not quartets.numel():
        return coordinates.new_empty((0,3))
    i,j,k,l = quartets.unbind(1)
    a = torch.nn.functional.normalize(coordinates[j]-coordinates[i],dim=-1,eps=1e-15)
    b = torch.nn.functional.normalize(coordinates[k]-coordinates[j],dim=-1,eps=1e-15)
    c = torch.nn.functional.normalize(coordinates[l]-coordinates[k],dim=-1,eps=1e-15)
    n1,n2 = torch.linalg.cross(a,b,dim=-1),torch.linalg.cross(b,c,dim=-1)
    # Smooth positive norms also keep coordinate derivatives finite at zero.
    s1 = torch.sqrt(n1.square().sum(-1)+1e-30)
    s2 = torch.sqrt(n2.square().sum(-1)+1e-30)
    cosine = ((n1*n2).sum(-1)/(s1*s2)).clamp(-1.,1.)
    transition = ((torch.minimum(s1,s2)-sine_tolerance)/sine_tolerance).clamp(0.,1.)
    reliability = transition.square()*(3.-2.*transition)
    features = reliability[:,None]*torch.stack((cosine,2.*cosine.square()-1.,4.*cosine.pow(3)-3.*cosine),-1)
    if legacy_missing_marker:
        features = features + (1.-reliability)[:,None]*coordinates.new_tensor([0.,-1.,0.])
    return features


class QuartetBlock(nn.Module):
    """Reversal-invariant messages coupling adjacent angles around a bond."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(4 * hidden + 12, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2 * hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        scalars: torch.Tensor,
        coordinates: torch.Tensor,
        quartets: torch.Tensor,
        order_matrix: torch.Tensor,
        cutoff: float,
        plane_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not quartets.numel():
            return scalars
        first, second, third, fourth = quartets.unbind(dim=1)
        d1 = torch.linalg.vector_norm(coordinates[first] - coordinates[second], dim=-1)
        d2 = torch.linalg.vector_norm(coordinates[second] - coordinates[third], dim=-1)
        d3 = torch.linalg.vector_norm(coordinates[third] - coordinates[fourth], dim=-1)
        cosine_left = torch.nn.functional.cosine_similarity(
            coordinates[first] - coordinates[second],
            coordinates[third] - coordinates[second],
            dim=-1,
        )
        cosine_right = torch.nn.functional.cosine_similarity(
            coordinates[second] - coordinates[third],
            coordinates[fourth] - coordinates[third],
            dim=-1,
        )
        if plane_features is None:
            cosine_torsion = torsion_cosine(coordinates, quartets)
            plane_features = torch.stack((cosine_torsion,2.*cosine_torsion.square()-1.,
                                           4.*cosine_torsion.pow(3)-3.*cosine_torsion),-1)
        order1 = order_matrix[first, second]
        order2 = order_matrix[second, third]
        order3 = order_matrix[third, fourth]
        endpoint_distance = torch.linalg.vector_norm(
            coordinates[first] - coordinates[fourth], dim=-1
        )
        geometry = torch.stack(
            (
                (d1 + d3) / cutoff,
                (d1 - d3).abs() / cutoff,
                d2 / cutoff,
                cosine_left + cosine_right,
                (cosine_left - cosine_right).abs(),
                plane_features[:,0],
                plane_features[:,1],
                plane_features[:,2],
                order1 + order3,
                (order1 - order3).abs(),
                order2,
                endpoint_distance / cutoff,
            ),
            dim=-1,
        )
        invariant = torch.cat(
            (
                scalars[second] + scalars[third],
                (scalars[second] - scalars[third]).abs(),
                scalars[first] + scalars[fourth],
                (scalars[first] - scalars[fourth]).abs(),
                geometry,
            ),
            dim=-1,
        )
        center_message, endpoint_message = self.message(invariant).chunk(2, dim=-1)
        update = torch.zeros_like(scalars)
        update.index_add_(0, second, center_message)
        update.index_add_(0, third, center_message)
        update.index_add_(0, first, endpoint_message)
        update.index_add_(0, fourth, endpoint_message)
        count = torch.zeros(
            (scalars.shape[0], 1), dtype=scalars.dtype, device=scalars.device
        )
        ones = torch.ones((quartets.shape[0], 1), dtype=scalars.dtype, device=scalars.device)
        for indices in (first, second, third, fourth):
            count.index_add_(0, indices, ones)
        return self.norm(scalars + update / count.clamp_min(1.0))


class GeometryRefiner(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
        layers_per_step: int = 2,
        refinement_steps: int = 1,
        n_rbf: int = 16,
        cutoff: float = 5.0,
        dropout: float = 0.0,
        max_bond_correction: float = 0.10,
        max_angle_correction_degrees: float = 10.0,
        max_atomic_number: int = 20,
        one_three_edges: bool = False,
        triplet_messages: bool = False,
        one_four_edges: bool = False,
        quartet_messages: bool = False,
        plane_feature_mode: str = 'legacy',
        plane_sine_tolerance: float = 1e-3,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.layers_per_step = layers_per_step
        self.refinement_steps = refinement_steps
        self.cutoff = cutoff
        self.max_bond_correction = max_bond_correction
        self.max_angle_correction = math.radians(max_angle_correction_degrees)
        self.one_three_edges = one_three_edges
        self.triplet_messages = triplet_messages
        self.one_four_edges = one_four_edges
        self.quartet_messages = quartet_messages
        if plane_feature_mode not in ('legacy','stable','stable_compatible'):
            raise ValueError('plane_feature_mode must be legacy, stable or stable_compatible')
        if not 0 < plane_sine_tolerance < .5:
            raise ValueError('Plane sine tolerance must be between0 and0.5')
        self.plane_feature_mode = plane_feature_mode
        self.plane_sine_tolerance = plane_sine_tolerance
        self.edge_feature_size = 6 + (5 if one_three_edges else 0) + (6 if one_four_edges else 0)
        self.embedding = nn.Embedding(max_atomic_number + 1, hidden)
        self.input_mlp = nn.Sequential(
            nn.Linear(hidden + 10, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)
        )
        self.rbf = RadialBasis(n_rbf, cutoff)
        self.blocks = nn.ModuleList(
            [
                PaiNNBlock(hidden, n_rbf, dropout, self.edge_feature_size)
                for _ in range(layers_per_step * refinement_steps)
            ]
        )
        self.triplet_blocks = nn.ModuleList(
            [
                TripletBlock(hidden, dropout)
                for _ in range(layers_per_step * refinement_steps)
            ]
            if triplet_messages
            else []
        )
        self.quartet_blocks = nn.ModuleList(
            [
                QuartetBlock(hidden, dropout)
                for _ in range(layers_per_step * refinement_steps)
            ]
            if quartet_messages
            else []
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)
        )
        self.bond_head = nn.Sequential(
            nn.Linear(2 * hidden + 2, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2),
            nn.SiLU(), nn.Linear(hidden // 2, 1),
        )
        self.angle_head = nn.Sequential(
            nn.Linear(3 * hidden + 5, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2),
            nn.SiLU(), nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.bond_head[-1].weight)
        nn.init.zeros_(self.bond_head[-1].bias)
        nn.init.zeros_(self.angle_head[-1].weight)
        nn.init.zeros_(self.angle_head[-1].bias)

    def _edges(
        self,
        coordinates: torch.Tensor,
        bonds: torch.Tensor,
        bond_orders: torch.Tensor,
        angles: torch.Tensor,
        quartets: torch.Tensor,
        hydrogen_bonds: torch.Tensor,
        hydrogen_bond_features: torch.Tensor,
        batch: torch.Tensor,
        plane_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_atoms = coordinates.shape[0]
        displacement = coordinates.unsqueeze(0) - coordinates.unsqueeze(1)  # i,j = r_j-r_i
        distances = torch.sqrt(torch.clamp((displacement * displacement).sum(dim=-1), min=1e-12))
        covalent = torch.zeros((n_atoms, n_atoms), dtype=torch.bool, device=coordinates.device)
        orders = torch.zeros((n_atoms, n_atoms), dtype=coordinates.dtype, device=coordinates.device)
        if bonds.numel():
            i, j = bonds[:, 0], bonds[:, 1]
            covalent[i, j] = covalent[j, i] = True
            orders[i, j] = orders[j, i] = bond_orders
        hbond = torch.zeros((n_atoms, n_atoms), dtype=torch.bool, device=coordinates.device)
        hbond_score = torch.zeros_like(distances)
        hbond_cosine = torch.zeros_like(distances)
        hbond_direction = torch.zeros_like(distances)
        if hydrogen_bonds.numel():
            hydrogen = hydrogen_bonds[:, 1]
            acceptor = hydrogen_bonds[:, 2]
            hbond[hydrogen, acceptor] = hbond[acceptor, hydrogen] = True
            scores = hydrogen_bond_features[:, 0]
            cosines = hydrogen_bond_features[:, 1]
            hbond_score[hydrogen, acceptor] = hbond_score[acceptor, hydrogen] = scores
            hbond_cosine[hydrogen, acceptor] = hbond_cosine[acceptor, hydrogen] = cosines
            hbond_direction[hydrogen, acceptor] = 1.0
            hbond_direction[acceptor, hydrogen] = -1.0

        one_three = torch.zeros((n_atoms, n_atoms), dtype=torch.bool, device=coordinates.device)
        one_three_features = []
        if self.one_three_edges:
            one_three_count = torch.zeros_like(distances)
            one_three_cosine_sum = torch.zeros_like(distances)
            one_three_order_sum = torch.zeros_like(distances)
            one_three_order_difference = torch.zeros_like(distances)
            if angles.numel():
                left, center, right = angles[:, 0], angles[:, 1], angles[:, 2]
                left_vector = coordinates[left] - coordinates[center]
                right_vector = coordinates[right] - coordinates[center]
                cosine = torch.nn.functional.cosine_similarity(
                    left_vector, right_vector, dim=-1
                )
                path_order_sum = orders[center, left] + orders[center, right]
                path_order_difference = (
                    orders[center, left] - orders[center, right]
                ).abs()
                for first, second in ((left, right), (right, left)):
                    one_three_count.index_put_(
                        (first, second),
                        torch.ones_like(cosine),
                        accumulate=True,
                    )
                    one_three_cosine_sum.index_put_(
                        (first, second), cosine, accumulate=True
                    )
                    one_three_order_sum.index_put_(
                        (first, second), path_order_sum, accumulate=True
                    )
                    one_three_order_difference.index_put_(
                        (first, second), path_order_difference, accumulate=True
                    )
            divisor = one_three_count.clamp_min(1.0)
            one_three = one_three_count > 0
            one_three_features = [
                one_three.to(coordinates.dtype),
                one_three_count.clamp_max(3.0) / 3.0,
                one_three_cosine_sum / divisor,
                one_three_order_sum / divisor,
                one_three_order_difference / divisor,
            ]
        one_four = torch.zeros((n_atoms, n_atoms), dtype=torch.bool, device=coordinates.device)
        one_four_features = []
        if self.one_four_edges:
            one_four_count = torch.zeros_like(distances)
            torsion_sum = torch.zeros_like(distances)
            torsion_second_sum = torch.zeros_like(distances)
            torsion_third_sum = torch.zeros_like(distances)
            path_order_sum = torch.zeros_like(distances)
            if quartets.numel():
                first, second, third, fourth = quartets.unbind(dim=1)
                if plane_features is None:
                    torsion = torsion_cosine(coordinates, quartets)
                    plane_features = torch.stack((torsion,2.*torsion.square()-1.,4.*torsion.pow(3)-3.*torsion),-1)
                order_sum = (
                    orders[first, second]
                    + orders[second, third]
                    + orders[third, fourth]
                )
                for start, end in ((first, fourth), (fourth, first)):
                    one_four_count.index_put_(
                        (start, end), torch.ones_like(plane_features[:,0]), accumulate=True
                    )
                    torsion_sum.index_put_((start, end), plane_features[:,0], accumulate=True)
                    torsion_second_sum.index_put_(
                        (start, end), plane_features[:,1], accumulate=True
                    )
                    torsion_third_sum.index_put_(
                        (start, end), plane_features[:,2], accumulate=True
                    )
                    path_order_sum.index_put_((start, end), order_sum, accumulate=True)
            divisor = one_four_count.clamp_min(1.0)
            one_four = one_four_count > 0
            one_four_features = [
                one_four.to(coordinates.dtype),
                one_four_count.clamp_max(3.0) / 3.0,
                torsion_sum / divisor,
                torsion_second_sum / divisor,
                torsion_third_sum / divisor,
                path_order_sum / divisor,
            ]
        same_molecule = batch.unsqueeze(0) == batch.unsqueeze(1)
        mask = ((distances < self.cutoff) | covalent | hbond | one_three | one_four) & same_molecule & ~torch.eye(
            n_atoms, dtype=torch.bool, device=coordinates.device
        )
        receivers, senders = torch.where(mask)
        edge_displacement = displacement[receivers, senders]
        edge_distances = distances[receivers, senders]
        directions = edge_displacement / edge_distances.unsqueeze(-1)
        feature_matrices = [
            covalent[receivers, senders].to(coordinates.dtype),
            orders[receivers, senders],
            hbond[receivers, senders].to(coordinates.dtype),
            hbond_score[receivers, senders],
            hbond_cosine[receivers, senders],
            hbond_direction[receivers, senders],
        ]
        feature_matrices.extend(
            feature[receivers, senders] for feature in one_three_features
        )
        feature_matrices.extend(
            feature[receivers, senders] for feature in one_four_features
        )
        edge_features = torch.stack(feature_matrices, dim=-1)
        return senders, receivers, directions, edge_distances, edge_features, orders

    @staticmethod
    def _global_context(scalars: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        count = int(batch.max()) + 1 if batch.numel() else 1
        pooled = torch.zeros((count, scalars.shape[-1]), dtype=scalars.dtype, device=scalars.device)
        pooled.index_add_(0, batch, scalars)
        sizes = torch.bincount(batch, minlength=count).to(scalars.dtype).unsqueeze(-1)
        return pooled / sizes.clamp_min(1.0)

    def forward(
        self,
        z: torch.Tensor,
        mass: torch.Tensor,
        descriptors: torch.Tensor,
        coordinates: torch.Tensor,
        bonds: torch.Tensor,
        bond_orders: torch.Tensor,
        angles: torch.Tensor,
        hydrogen_bonds: torch.Tensor,
        hydrogen_bond_features: torch.Tensor,
        batch: torch.Tensor,
        quartets: torch.Tensor | None = None,
        return_features: bool = False,
        precise_coordinates: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if quartets is None:
            quartets = torch.empty((0, 4), dtype=torch.long, device=coordinates.device)
        plane_features = None
        if self.plane_feature_mode != 'legacy' and (self.one_four_edges or self.quartet_messages):
            precise = precise_coordinates if precise_coordinates is not None else coordinates
            if precise.dtype != torch.float64:
                raise ValueError('Stable mode requires precise_coordinates from original float64 source data')
            if precise.shape != coordinates.shape or precise.device != coordinates.device:
                raise ValueError('Precise coordinates must match network geometry shape and device; use CPU/CUDA for stable mode')
            if not torch.isfinite(precise).all():
                raise ValueError('Source geometry must be finite')
            if not torch.equal(precise.to(coordinates.dtype),coordinates):
                raise ValueError('Precise coordinates are stale or do not describe the supplied source geometry')
            plane_features = stable_plane_features(precise,quartets,self.plane_sine_tolerance,
                legacy_missing_marker=self.plane_feature_mode=='stable_compatible').to(coordinates.dtype)
        scalars = self.input_mlp(torch.cat((self.embedding(z), mass, descriptors), dim=-1))
        vectors = torch.zeros(
            (coordinates.shape[0], self.hidden, 3), dtype=coordinates.dtype, device=coordinates.device
        )
        senders, receivers, directions, distances, edge_features, order_matrix = self._edges(
            coordinates,
            bonds,
            bond_orders,
            angles,
            quartets,
            hydrogen_bonds,
            hydrogen_bond_features,
            batch,
            plane_features,
        )
        radial = self.rbf(distances)
        for index, block in enumerate(self.blocks):
            scalars, vectors = block(
                scalars, vectors, senders, receivers, directions, radial, edge_features
            )
            if self.triplet_messages:
                scalars = self.triplet_blocks[index](
                    scalars, coordinates, angles, order_matrix, self.cutoff
                )
            if self.quartet_messages:
                scalars = self.quartet_blocks[index](
                    scalars, coordinates, quartets, order_matrix, self.cutoff, plane_features
                )
            context = self._global_context(scalars, batch)
            scalars = scalars + self.global_mlp(context)[batch]

        if bonds.numel():
            left, right = bonds[:, 0], bonds[:, 1]
            bond_distance = torch.linalg.vector_norm(coordinates[left] - coordinates[right], dim=-1)
            bond_input = torch.cat(
                (
                    scalars[left] + scalars[right],
                    (scalars[left] - scalars[right]).abs(),
                    (bond_distance / self.cutoff).unsqueeze(-1),
                    bond_orders.unsqueeze(-1),
                ),
                dim=-1,
            )
            bond_correction = self.max_bond_correction * torch.tanh(self.bond_head(bond_input).squeeze(-1))
        else:
            bond_correction = coordinates.new_empty(0)

        if angles.numel():
            left, center, right = angles[:, 0], angles[:, 1], angles[:, 2]
            left_vector = coordinates[left] - coordinates[center]
            right_vector = coordinates[right] - coordinates[center]
            left_distance = torch.linalg.vector_norm(left_vector, dim=-1)
            right_distance = torch.linalg.vector_norm(right_vector, dim=-1)
            cosine = torch.nn.functional.cosine_similarity(left_vector, right_vector, dim=-1)
            left_order = order_matrix[center, left]
            right_order = order_matrix[center, right]
            geometry = torch.stack(
                (
                    cosine,
                    (left_distance + right_distance) / self.cutoff,
                    (left_distance - right_distance).abs() / self.cutoff,
                    left_order + right_order,
                    (left_order - right_order).abs(),
                ),
                dim=-1,
            )
            angle_input = torch.cat(
                (
                    scalars[center],
                    scalars[left] + scalars[right],
                    (scalars[left] - scalars[right]).abs(),
                    geometry,
                ),
                dim=-1,
            )
            angle_correction = self.max_angle_correction * torch.tanh(
                self.angle_head(angle_input).squeeze(-1)
            )
        else:
            angle_correction = coordinates.new_empty(0)

        result = {
            "bond_correction": bond_correction,
            "angle_correction": angle_correction,
        }
        if return_features:
            result['node_features'] = scalars
            result['order_matrix'] = order_matrix
        return result
