"""Differentiable metric fitting for the resident conservative Hermite kernel.

This is the same scalar covariance as EnvelopedHermiteResidual, evaluated with
Torch solely to differentiate its metric parameters. Runtime PES evaluation
and serialization remain with the NumPy owner. Controls never enter this API.
"""
import numpy as np


def symmetry_metric_groups(permutations):
    """Tie metric lengths exactly on orbits of the complete feature group."""
    p = np.asarray(permutations)
    if p.ndim != 2 or not len(p) or p.dtype.kind not in 'iu':
        raise ValueError('integer feature permutation group required')
    n = p.shape[1]
    group = {tuple(row) for row in p}
    if (tuple(range(n)) not in group or any(sorted(row) != list(range(n)) for row in p)
            or any(tuple(a[b]) not in group for a in p for b in p)):
        raise ValueError('closed feature permutation group required')
    orbits = [min(row[i] for row in p) for i in range(n)]
    labels = sorted(set(orbits))
    return np.array([labels.index(i) for i in orbits], int)


def covariance_torch(template, log_lengths, mixture):
    """Exact Gaussian/Matern-5/2 energy/gradient covariance of ``template``.

    The envelope operator is independent of the metric and is reused verbatim
    from the existing owner, including its full energy/force product rule.
    """
    import torch
    if template.interaction_order:
        raise ValueError('this metric optimizer supports the full Gaussian/Matern covariance only')
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
    x, dx = tensor(template.points), tensor(template.directions)
    transform = tensor(template.envelope_operator(template.points, template.directions))
    n, k, d = dx.shape
    precision = torch.exp(-2*log_lengths)
    permutations = template.symmetry_permutations
    if template.symmetry_matrices:
        images=((x@tensor(m),dx@tensor(m)) for m in template.symmetry_matrices)
    elif permutations:
        images=((x[:, list(p)],dx[:, :, list(p)]) for p in permutations)
    else:
        images=((x*signs,dx*signs) for signs in (tensor(np.ones(d)),tensor(template.reflection)))
    result = torch.zeros((n, k+1, n, k+1), dtype=torch.float64)
    for y, dy in images:
        delta = x[:, None]-y[None]
        u = delta*precision
        squared = torch.sum(delta*u, dim=2)
        gaussian = torch.exp(-.5*squared)
        # A finite zero-distance limit also gives finite metric derivatives.
        radius = torch.sqrt(torch.clamp(squared, min=1.e-30))
        exp_m = torch.exp(-np.sqrt(5.)*radius)
        kernel = (1-mixture)*gaussian+mixture*(1+np.sqrt(5.)*radius+5/3*squared)*exp_m
        first = (1-mixture)*gaussian+mixture*5/3*(1+np.sqrt(5.)*radius)*exp_m
        second = (1-mixture)*gaussian+mixture*25/3*exp_m
        left = torch.einsum('nad,nmd->nma', dx, u)
        right = torch.einsum('mbd,nmd->nmb', dy, u)
        mixed = (first[:, :, None, None]*torch.einsum('nad,mbd,d->nmab', dx, dy, precision)
                 -second[:, :, None, None]*left[:, :, :, None]*right[:, :, None, :])
        top = torch.cat((kernel[:, :, None], first[:, :, None]*right), dim=2)
        bottom = torch.cat((-first[:, :, None, None]*left[:, :, :, None], mixed), dim=3)
        bare = torch.cat((top[:, :, None, :], bottom), dim=2).permute(0, 2, 1, 3)
        result = result+torch.einsum('nai,nimj,mbj->namb', transform, bare, transform)
    return template.covariance_scale*result.reshape(n*(k+1), n*(k+1))


def configuration_deletion_torch(covariance, targets, block_size, log_noise):
    """Delete each complete E/G block from a ridge solve, analytically.

    Relative diagonal regularization commutes with the observation units.
    The result is conditional on a supplied physical mean fitted to training.
    """
    import torch
    count = len(covariance)
    if targets.shape[0] != count or count % block_size:
        raise ValueError('complete matching configuration blocks required')
    scale = torch.sqrt(torch.clamp(torch.diag(covariance), min=1.e-30))
    matrix = covariance/scale[:, None]/scale[None, :]
    identity = torch.eye(count, dtype=torch.float64)
    matrix = (matrix+matrix.T)/2+(torch.exp(2*log_noise)+1.e-12)*identity
    factor = torch.linalg.cholesky(matrix)
    alpha = torch.cholesky_solve(targets/scale[:, None], factor)
    precision = torch.cholesky_inverse(factor)
    n = count//block_size
    blocks = precision.reshape(n, block_size, n, block_size)
    indices = torch.arange(n)
    diagonal = blocks[indices, :, indices, :]
    errors = torch.linalg.solve(diagonal, alpha.reshape(n, block_size, -1))
    errors = errors*scale.reshape(n, block_size, 1)
    coefficients = alpha/scale[:, None]
    training_error = ((torch.exp(2*log_noise)+1.e-12)*alpha*scale[:, None]).reshape(n, block_size, -1)
    return errors, coefficients, training_error
