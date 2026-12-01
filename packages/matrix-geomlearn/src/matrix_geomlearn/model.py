"""PaiNN-style equivariant molecular encoder with typed graph readouts."""

from __future__ import annotations

import torch
from torch import nn


def _mlp(input_size: int, hidden: int, output_size: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_size, hidden), nn.SiLU(), nn.Linear(hidden, output_size))


class EquivariantInteraction(nn.Module):
    """Scalar/vector message block; vector channels transform as Cartesian vectors."""

    def __init__(self, width: int, radial_size: int, edge_size: int, *, global_context: bool = False, dropout: float = 0.0):
        super().__init__()
        self.filter = _mlp(radial_size + edge_size, width, 4 * width)
        self.scalar_update = _mlp(4 * width, 2 * width, width)
        self.scalar_norm = nn.LayerNorm(width)
        self.context = _mlp(width, width, width) if global_context else None
        self.dropout = nn.Dropout(dropout)
        self.vector_mix = nn.Linear(width, width, bias=False)
        self.vector_gate = nn.Linear(width, width)
        self.vector_gate_update = nn.Linear(width, width)
        nn.init.zeros_(self.vector_gate_update.weight)
        nn.init.zeros_(self.vector_gate_update.bias)

    def forward(
        self,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        radial_edge: torch.Tensor,
        unit: torch.Tensor,
        sender: torch.Tensor,
        receiver: torch.Tensor,
        graph: torch.Tensor,
        graph_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = scalar.shape[1]
        filters = self.filter(radial_edge).reshape(-1, 4, width)
        s_to_s, v_to_s, s_to_v, v_to_v = filters.unbind(1)
        vector_projection = (vector[sender] * unit.unsqueeze(-1)).sum(dim=1)
        scalar_message = s_to_s * scalar[sender] + v_to_s * vector_projection
        vector_message = (
            s_to_v.unsqueeze(1) * scalar[sender].unsqueeze(1) * unit.unsqueeze(-1)
            + v_to_v.unsqueeze(1) * vector[sender]
        )
        scalar_aggregate = torch.zeros_like(scalar).index_add_(0, receiver, scalar_message)
        vector_aggregate = torch.zeros_like(vector).index_add_(0, receiver, vector_message)
        degree = torch.zeros((len(scalar), 1), dtype=scalar.dtype, device=scalar.device)
        degree.index_add_(0, receiver, torch.ones((len(receiver), 1), dtype=scalar.dtype, device=scalar.device))
        scalar_aggregate = scalar_aggregate / degree.clamp_min(1.0)
        vector_aggregate = vector_aggregate / degree.clamp_min(1.0).unsqueeze(-1)

        pooled = torch.zeros((graph_count, width), dtype=scalar.dtype, device=scalar.device)
        pooled.index_add_(0, graph, scalar)
        counts = torch.bincount(graph, minlength=graph_count).clamp_min(1).unsqueeze(1)
        pooled = pooled / counts

        vector = self.vector_mix(vector + vector_aggregate)
        vector = vector + torch.sigmoid(self.vector_gate(scalar)).unsqueeze(1) * vector
        vector_norm = torch.sqrt(vector.square().sum(dim=1).clamp_min(1.0e-12))
        global_state = self.context(pooled) if self.context is not None else pooled
        scalar_update = self.dropout(self.scalar_update(
            torch.cat((scalar, scalar_aggregate, vector_norm, global_state[graph]), dim=1)
        ))
        scalar = self.scalar_norm(scalar + scalar_update)
        vector = vector + self.vector_gate_update(scalar).unsqueeze(1) * vector_aggregate
        return scalar, vector


class SynthonGeometryNetwork(nn.Module):
    """Rotation/translation-invariant geometry correction with equivariant states.

    The atom encoder carries scalar and vector channels in PaiNN form. Typed
    covalent, spatial, and hydrogen-bond edges share equivariant radial filters;
    molecule pooling is broadcast at every interaction block. Joint bond and
    valence-angle heads emit bounded residuals in internal-coordinate space.
    """

    radial_size = 24
    cutoff_angstrom = 6.0

    def __init__(self, node_size: int, *, width: int = 96, depth: int = 4, edge_size: int = 5,
                 global_context: bool = False, dropout: float = 0.0,
                 vector_readout: bool = False, raw_bond_readout: bool = False,
                 torsion_readout: bool = False):
        super().__init__()
        self.node_size, self.width, self.depth, self.edge_size = node_size, width, depth, edge_size
        self.global_context, self.dropout_rate = global_context, dropout
        self.vector_readout = vector_readout
        self.raw_bond_readout = raw_bond_readout
        self.torsion_readout = torsion_readout
        self.register_buffer("node_mean", torch.zeros(node_size))
        self.register_buffer("node_std", torch.ones(node_size))
        self.register_buffer("radial_centers", torch.linspace(0.0, self.cutoff_angstrom, self.radial_size))
        self.embed = _mlp(node_size, width, width)
        self.interactions = nn.ModuleList(
            EquivariantInteraction(width, self.radial_size, edge_size,
                                   global_context=global_context, dropout=dropout) for _ in range(depth)
        )
        self.head_dropout = nn.Dropout(dropout)
        self.bond_head = _mlp((5 if vector_readout else 3) * width + 2
                              + (2 * node_size if raw_bond_readout else 0), width, 1)
        self.angle_head = _mlp((7 if vector_readout else 3) * width + 5, width, 1)
        self.torsion_head = _mlp(4 * width + 3, width, 1) if torsion_readout else None
        nn.init.zeros_(self.bond_head[-1].weight)
        nn.init.zeros_(self.bond_head[-1].bias)
        nn.init.zeros_(self.angle_head[-1].weight)
        nn.init.zeros_(self.angle_head[-1].bias)
        if self.torsion_head is not None:
            nn.init.zeros_(self.torsion_head[-1].weight)
            nn.init.zeros_(self.torsion_head[-1].bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        node = (batch["node"] - self.node_mean) / self.node_std
        scalar = self.embed(node)
        vector = scalar.new_zeros((len(scalar), 3, self.width))
        sender, receiver = batch["edge_index"].unbind(1)
        coordinates = batch["coordinates"]
        displacement = coordinates[receiver] - coordinates[sender]
        distance = torch.linalg.vector_norm(displacement, dim=1).clamp_min(1.0e-8)
        unit = displacement / distance.unsqueeze(1)
        centers = self.radial_centers.to(distance)
        radial = torch.exp(-((distance.unsqueeze(1) - centers) / 0.30) ** 2)
        envelope = 0.5 * (torch.cos(torch.pi * distance / self.cutoff_angstrom) + 1.0)
        envelope = torch.where(distance <= self.cutoff_angstrom, envelope, torch.zeros_like(envelope))
        radial = radial * envelope.unsqueeze(1)
        edge_descriptors = torch.cat((radial, batch["edge_features"][:, 1:]), dim=1)
        graph = batch["graph_index"]
        graph_count = int(batch["graph_count"])
        for interaction in self.interactions:
            scalar, vector = interaction(
                scalar, vector, edge_descriptors, unit, sender, receiver,
                graph, graph_count,
            )

        bonds = batch["bonds"]
        if len(bonds):
            hi, hj = scalar[bonds[:, 0]], scalar[bonds[:, 1]]
            bond_input = torch.cat((hi + hj, torch.abs(hi - hj), hi * hj,
                                    batch["bond_source"].unsqueeze(1), batch["bond_order"].unsqueeze(1)), dim=1)
            if self.vector_readout:
                bond_axis = coordinates[bonds[:, 1]] - coordinates[bonds[:, 0]]
                bond_axis = bond_axis / torch.linalg.vector_norm(bond_axis, dim=1).clamp_min(1.0e-8).unsqueeze(1)
                vi, vj = vector[bonds[:, 0]], vector[bonds[:, 1]]
                pi = (vi * bond_axis.unsqueeze(-1)).sum(dim=1)
                pj = (vj * bond_axis.unsqueeze(-1)).sum(dim=1)
                bond_input = torch.cat((bond_input, pi - pj, (vi * vj).sum(dim=1)), dim=1)
            if self.raw_bond_readout:
                ni, nj = node[bonds[:, 0]], node[bonds[:, 1]]
                bond_input = torch.cat((bond_input, ni + nj, torch.abs(ni - nj)), dim=1)
            bond_delta = 0.10 * torch.tanh(self.bond_head(self.head_dropout(bond_input)).squeeze(1))
        else:
            bond_delta = scalar.new_zeros((0,))
        angles = batch["angles"]
        if len(angles):
            outer_i, center, outer_k = scalar[angles[:, 0]], scalar[angles[:, 1]], scalar[angles[:, 2]]
            adjacent = batch["angle_adjacent"]
            source_cos = torch.cos(torch.deg2rad(batch["angle_source"])).unsqueeze(1)
            symmetric = torch.stack((adjacent[:, 0] + adjacent[:, 1],
                                     torch.abs(adjacent[:, 0] - adjacent[:, 1]),
                                     adjacent[:, 2] + adjacent[:, 3],
                                     torch.abs(adjacent[:, 2] - adjacent[:, 3])), dim=1)
            angle_input = torch.cat((center, outer_i + outer_k, torch.abs(outer_i - outer_k),
                                     source_cos, symmetric), dim=1)
            if self.vector_readout:
                left = coordinates[angles[:, 0]] - coordinates[angles[:, 1]]
                right = coordinates[angles[:, 2]] - coordinates[angles[:, 1]]
                left = left / torch.linalg.vector_norm(left, dim=1).clamp_min(1.0e-8).unsqueeze(1)
                right = right / torch.linalg.vector_norm(right, dim=1).clamp_min(1.0e-8).unsqueeze(1)
                vc = vector[angles[:, 1]]
                vi, vk = vector[angles[:, 0]], vector[angles[:, 2]]
                center_left = (vc * left.unsqueeze(-1)).sum(dim=1)
                center_right = (vc * right.unsqueeze(-1)).sum(dim=1)
                outer_left = (vi * left.unsqueeze(-1)).sum(dim=1)
                outer_right = (vk * right.unsqueeze(-1)).sum(dim=1)
                angle_input = torch.cat((angle_input, center_left + center_right,
                                         torch.abs(center_left - center_right),
                                         outer_left + outer_right, (vi * vk).sum(dim=1)), dim=1)
            angle_delta = 10.0 * torch.tanh(self.angle_head(self.head_dropout(angle_input)).squeeze(1))
        else:
            angle_delta = scalar.new_zeros((0,))
        if self.torsion_head is None:
            return bond_delta, angle_delta
        torsions = batch["torsions"]
        if len(torsions):
            i, j, k, ell = torsions.unbind(1)
            outer = scalar[i] + scalar[ell]
            center = scalar[j] + scalar[k]
            outer_difference = torch.abs(scalar[i] - scalar[ell])
            center_difference = torch.abs(scalar[j] - scalar[k])
            phase = batch["torsion_source"]
            end_distance = torch.linalg.vector_norm(coordinates[i] - coordinates[ell], dim=1)
            features = torch.cat((outer, center, outer_difference, center_difference,
                                  torch.sin(phase).unsqueeze(1), torch.cos(phase).unsqueeze(1),
                                  end_distance.unsqueeze(1)), dim=1)
            torsion_delta = 0.5 * torch.tanh(self.torsion_head(self.head_dropout(features)).squeeze(1))
        else:
            torsion_delta = scalar.new_zeros((0,))
        return bond_delta, angle_delta, torsion_delta


def collate(records: list[dict]) -> dict[str, torch.Tensor | int]:
    """Batch separate molecules without mixing graph, bond, or angle indices."""
    nodes, coords, edges, edge_features, bonds, angles = [], [], [], [], [], []
    bond_source, bond_target, bond_order = [], [], []
    angle_source, angle_target, angle_adjacent, graph_index = [], [], [], []
    higher_order = all("torsions" in record for record in records)
    torsions, torsion_source, torsion_target = [], [], []
    offset = 0
    for graph_id, record in enumerate(records):
        count = len(record["node"])
        nodes.append(record["node"])
        coords.append(record["coordinates"])
        graph_index.extend([graph_id] * count)
        edges.append(record["edge_index"] + offset)
        edge_features.append(record["edge_features"])
        bonds.append(record["bonds"] + offset)
        angles.append(record["angles"] + offset)
        bond_source.append(record["bond_source"])
        bond_target.append(record["bond_target"])
        bond_order.append(record["bond_order"])
        angle_source.append(record["angle_source"])
        angle_target.append(record["angle_target"])
        angle_adjacent.append(record["angle_adjacent"])
        if higher_order:
            torsions.append(record["torsions"] + offset)
            torsion_source.append(record["torsion_source"])
            torsion_target.append(record["torsion_target"])
        offset += count
    import numpy as np

    def cat(items, dtype):
        return torch.as_tensor(np.concatenate(items, axis=0), dtype=dtype)

    batch = {
        "node": cat(nodes, torch.float32), "coordinates": cat(coords, torch.float32),
        "edge_index": cat(edges, torch.long), "edge_features": cat(edge_features, torch.float32),
        "bonds": cat(bonds, torch.long), "angles": cat(angles, torch.long),
        "bond_source": cat(bond_source, torch.float32), "bond_target": cat(bond_target, torch.float32),
        "bond_order": cat(bond_order, torch.float32),
        "angle_source": cat(angle_source, torch.float32), "angle_target": cat(angle_target, torch.float32),
        "angle_adjacent": cat(angle_adjacent, torch.float32),
        "graph_index": torch.as_tensor(graph_index, dtype=torch.long), "graph_count": len(records),
    }
    if higher_order:
        batch.update({
            "torsions": cat(torsions, torch.long),
            "torsion_source": cat(torsion_source, torch.float32),
            "torsion_target": cat(torsion_target, torch.float32),
        })
    return batch
