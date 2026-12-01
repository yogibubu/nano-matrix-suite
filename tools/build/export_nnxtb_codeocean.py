"""Export the Code Ocean NN only; no external electronic calculator at runtime.

Run with the capsule's Python environment. The resulting TorchScript module
contains the pretrained equivariant operations and weights, not dxtb or its SCF.
The native calculator needs only PyTorch to evaluate this graph and its AD.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import tempfile
import os

import torch


class Encoder(torch.nn.Module):
    """Tensor-only forward of the official ScaleShiftMACExTB unified network."""

    def __init__(self, model):
        super().__init__()
        if (model.use_custom_ranges or model.use_scale_predictor
                or not model.separate_output_heads or model.outdim_pair
                or model.scatter_method != 'scatter_mean'):
            raise ValueError('Unsupported official encoder configuration')
        self.node_embedding = model.node_embedding
        self.spherical_harmonics = model.spherical_harmonics
        self.radial_embedding = model.radial_embedding
        self.interactions = model.interactions
        self.products = model.products
        self.output_heads = model.output_heads
        self.output_globpar_heads = model.output_globpar_heads
        self.register_buffer('atomic_numbers', model.atomic_numbers)
        self.register_buffer('element_scale', model.half_range_pt)
        self.register_buffer('global_scale', model.half_range_pt_globpar)

    def forward(self, xyz, numbers, edges):
        attrs = (numbers[:, None] == self.atomic_numbers[None, :]).to(xyz.dtype)
        features = self.node_embedding(attrs)
        vectors = xyz[edges[1]] - xyz[edges[0]]
        lengths = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        angular = self.spherical_harmonics(vectors)
        radial = self.radial_embedding(lengths, attrs, edges, self.atomic_numbers)
        for interaction, product in zip(self.interactions, self.products):
            features, residual = interaction(attrs, features, angular, radial, edges)
            features = product(features, residual, attrs)
        features = torch.cat((features, attrs), dim=-1)
        elements = torch.cat([head(features) for head in self.output_heads], dim=1)
        global_features = features.mean(dim=0, keepdim=True)
        globals_ = torch.cat([head(global_features) for head in self.output_globpar_heads], dim=1)
        return elements*self.element_scale, globals_*self.global_scale


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    config_path, checkpoint, output = (p.resolve() for p in (args.config, args.checkpoint, args.output))
    if output.exists():
        raise FileExistsError(output)
    from nnxtb import Config
    from nnxtb.models import MaceModelConfig
    from nnxtb.calculators.inference import load_checkpoint
    config = Config.from_yaml(config_path)
    pc = config.get_parameter_configs()
    sizes = [sum(pc['dxtb_element_param_lengths']), len(pc['dxtb_global_params']), 0]
    spec = MaceModelConfig(
        outdim=sizes[0], outdim_globpar=sizes[1], outdim_pair=0,
        unique_atomic_numbers=config.data.unique_atomic_numbers,
        **{key: getattr(config.model, key) for key in (
            'r_max', 'hidden_irreps', 'cnt_size', 'num_interactions', 'max_ell',
            'correlation', 'num_channels', 'max_L', 'interaction', 'model')},
    )
    old_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='matrix-nnxtb-export-') as scratch:
        try:
            os.chdir(scratch)
            with open('export.log', 'w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                model = spec.create_model(
                    half_range_pt=[config.model.output_scaling_elempar]*sizes[0],
                    half_range_pt_globpar=[config.model.output_scaling_globpar]*sizes[1],
                    half_range_pt_pair=[], device=torch.device('cpu'))
                loaded = load_checkpoint(model, checkpoint)
        finally:
            os.chdir(old_cwd)
    model.eval().requires_grad_(False)
    encoder = Encoder(model.mace_model_unified).eval()
    xyz = torch.tensor([[0.,0.,0.], [.758602,0.,.504284], [-.758602,0.,.504284]], dtype=torch.float64)
    numbers = torch.tensor([8,1,1])
    edges = torch.tensor([[0,0,1,1,2,2],[1,2,0,2,0,1]])
    module = torch.jit.trace(encoder, (xyz, numbers, edges), check_trace=False)
    graph_path = output.with_suffix('.torchscript.pt')
    if graph_path.exists():
        raise FileExistsError(graph_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(module, str(graph_path))
    manifest = {
        'format': 'MATRIX-NNXTB-CodeOcean', 'version': 1,
        'parameter_profile': 'codeocean-v1-libcint-fixed-basis',
        'reference_ev_to_hartree': 0.03674932217565494,
        'capsule': 'https://codeocean.com/capsule/1479726/tree/v1',
        'source_checkpoint_sha256': digest(checkpoint),
        'encoder': graph_path.name, 'encoder_sha256': digest(graph_path),
        'coordinate_unit': 'angstrom', 'cutoff_angstrom': config.model.r_max,
        'elements': config.data.unique_atomic_numbers,
        'element_heads': pc['dxtb_element_params'],
        'element_head_lengths': pc['dxtb_element_param_lengths'],
        'global_heads': pc['dxtb_global_params'],
        'loaded_source_tensors': loaded['loaded_tensors'],
        'export_torch_version': str(torch.__version__),
    }
    output.write_text(json.dumps(manifest, indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
