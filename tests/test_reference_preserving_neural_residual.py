import numpy as np
import pytest

torch = pytest.importorskip("torch")
from matrix_architect.neural_residual import ReferencePreservingNeuralResidual


def model():
    field = ReferencePreservingNeuralResidual(
        [0.0, 0.0], [1.0, 1.0], hidden=2, permutations=[[0, 1], [1, 0]], energy_scale_hartree=1.0
    )
    with torch.no_grad():
        field.network[0].weight[:] = torch.tensor([[0.4, -0.7], [0.2, 0.8]])
        field.network[0].bias[:] = torch.tensor([0.1, -0.2])
        field.network[2].weight[:] = torch.tensor([[0.6, -0.3]])
    return field


def inputs(t):
    z = np.array([[t, t * t]])
    ref = np.array([[0.2 * t, 0.3 * t]])
    return (
        z,
        np.array([[[1.0, 2 * t]]]),
        ref,
        np.array([[[0.2, 0.3]]]),
        np.array([np.exp(-t)]),
        np.array([[-np.exp(-t)]]),
    )


def test_energy_gradient_and_second_derivative_against_independent_differences():
    field = model()
    t = 0.7
    h = 1e-5
    value, gradient = field.jets(*inputs(t))
    a = field.jets(*inputs(t + h))
    b = field.jets(*inputs(t - h))
    assert np.allclose(
        gradient.detach(), (a[0].detach() - b[0].detach())[:, None] / (2 * h), rtol=1e-8, atol=1e-10
    )
    # Differentiation through the coordinate-map derivatives must remain possible.
    x = torch.tensor(t, dtype=torch.float64, requires_grad=True)
    z = torch.stack((x, x * x))[None]
    ref = torch.stack((0.2 * x, 0.3 * x))[None]
    e, g = field.jets(
        z,
        torch.stack((torch.ones_like(x), 2 * x))[None, None],
        ref,
        torch.tensor([[[0.2, 0.3]]]),
        torch.exp(-x)[None],
        -torch.exp(-x)[None, None],
    )
    second = torch.autograd.grad(g.sum(), x)[0]
    fd = (a[1] - b[1]).detach().numpy() / (2 * h)
    assert np.allclose(second.detach(), fd, rtol=1e-7, atol=1e-9)


def test_reference_path_and_symmetry_and_serialization():
    field = model()
    a = list(inputs(0.8))
    e, g = field.jets(a[0], a[1], a[0].copy(), a[1].copy(), a[4], a[5])
    assert np.max(abs(e.detach().numpy())) == 0
    assert np.max(abs(g.detach().numpy())) == 0
    e, g = field.jets(*a)
    p = [1, 0]
    other = field.jets(a[0][:, p], a[1][:, :, p], a[2][:, p], a[3][:, :, p], a[4], a[5])
    assert np.allclose(e.detach(), other[0].detach())
    assert np.allclose(g.detach(), other[1].detach())
    recovered = ReferencePreservingNeuralResidual.from_dict(field.to_dict())
    assert np.allclose(recovered.jets(*a)[0].detach(), e.detach())


def test_zero_envelope_and_invalid_group():
    field = model()
    a = list(inputs(0.8))
    a[4] *= 0
    a[5] *= 0
    e, g = field.jets(*a)
    assert torch.count_nonzero(e) == 0 and torch.count_nonzero(g) == 0
    with pytest.raises(ValueError):
        ReferencePreservingNeuralResidual(
            [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], permutations=[[0, 1, 2], [1, 2, 0]]
        )
    with pytest.raises(ValueError):
        ReferencePreservingNeuralResidual([0.0, 1.0], [1.0, 1.0], permutations=[[0, 1], [1, 0]])


def test_energy_force_fit_and_exclusion_of_external_targets():
    from matrix_architect.neural_residual import fit_reference_preserving_residual

    t = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 0.1, 0.5])
    z = t[:, None]
    dz = np.ones((len(t), 1, 1))
    ref = np.zeros_like(z)
    dr = np.zeros_like(dz)
    envelope = np.exp(-0.2 * t * t)
    derivative = (-0.4 * t * envelope)[:, None]
    a = np.tanh(2 * t + 0.1)
    f = 0.1 * (a - np.tanh(0.1))
    target = np.column_stack((envelope * f, envelope * 0.2 * (1 - a * a) + derivative[:, 0] * f))
    args = (z, dz, ref, dr, envelope, derivative)
    options = dict(
        training_indices=np.arange(6),
        domain_indices=np.zeros(8, dtype=int),
        permutations=[[0]],
        hidden_by_domain={0: 2},
        energy_scale_hartree=0.1,
        regularization=1e-10,
        adam_steps=100,
        lbfgs_steps=1,
        least_squares_steps=300,
        row_weights=np.ones_like(target) * 100,
    )
    models, pred, report = fit_reference_preserving_residual(*args, target, **options)
    assert np.max(abs(pred - target)) < 2e-4
    assert not report["qualified"] and report["normalization_uses_training_only"]
    # A second tiny run proves external E and G cannot enter the optimizer.
    options.update(adam_steps=2, lbfgs_steps=2, least_squares_steps=0)
    changed = target.copy()
    changed[6:] += 1e6
    one = fit_reference_preserving_residual(*args, target, **options)[0][0].to_dict()
    two = fit_reference_preserving_residual(*args, changed, **options)[0][0].to_dict()
    assert one == two


def test_bounded_positive_component_factor_and_force():
    from matrix_architect.neural_residual import scaled_component_residual

    x = torch.tensor([-0.8, 0.3, 1.1], dtype=torch.float64)
    value = 0.4 * x
    derivative = torch.full((3, 1), 0.4, dtype=torch.float64)
    prior = torch.column_stack((torch.exp(3 * x), 3 * torch.exp(3 * x)))
    e, g = scaled_component_residual(value, derivative, prior)

    def energy(t):
        return torch.exp(3 * t) * torch.expm1(3 * torch.tanh(0.4 * t / 3))

    h = 1e-5
    fd = (energy(x + h) - energy(x - h)) / (2 * h)
    assert torch.allclose(e, energy(x), atol=1e-12)
    assert torch.allclose(g[:, 0], fd, rtol=1e-8, atol=1e-9)
    big = torch.tensor([-1e4, 0.0, 1e4], dtype=torch.float64)
    e, _ = scaled_component_residual(big, derivative, prior)
    multiplier = (prior[:, 0] + e) / prior[:, 0]
    assert torch.all(multiplier >= np.exp(-3) - 1e-14)
    assert torch.all(multiplier <= np.exp(3) + 1e-14)


def test_shared_repulsive_attractive_outputs_and_roundtrip():
    from matrix_architect.neural_residual import scaled_component_residual

    field = ReferencePreservingNeuralResidual(
        [0.0, 0.0],
        [1.0, 1.0],
        hidden=3,
        outputs=2,
        permutations=[[0, 1], [1, 0]],
        energy_scale_hartree=1.0,
    )
    with torch.no_grad():
        field.network[-1].weight[:] = torch.tensor([[0.3, -0.2, 0.4], [-0.5, 0.1, 0.2]])

    def evaluate(t):
        args = inputs(t)
        log, derivative = field.jets(*args)
        e = torch.tensor([[np.exp(2 * t), -np.exp(-t)]], dtype=torch.float64)
        g = torch.tensor([[[2 * np.exp(2 * t), np.exp(-t)]]], dtype=torch.float64)
        prior = torch.cat((e[:, None], g), dim=1)
        return scaled_component_residual(log, derivative, prior)

    h = 1e-5
    e, g = evaluate(0.7)
    fd = (evaluate(0.7 + h)[0] - evaluate(0.7 - h)[0]) / (2 * h)
    assert torch.allclose(g[:, 0], fd, rtol=1e-7, atol=1e-9)
    recovered = ReferencePreservingNeuralResidual.from_dict(field.to_dict())
    assert recovered.outputs == 2
    assert torch.allclose(recovered.jets(*inputs(0.7))[0], field.jets(*inputs(0.7))[0])


def test_smooth_partition_is_fitted_jointly_and_differentiated():
    from matrix_architect.partitioned_residual import contact_weight_jets
    from matrix_architect.neural_residual import fit_reference_preserving_residual
    x = np.linspace(-.8, .8, 13)
    z = x[:, None]
    dz = np.ones((len(x), 1, 1))
    weights, derivatives = contact_weight_jets(
        np.c_[x, -x], np.tile([[[1., -1.]]], (len(x), 1, 1)), width=.4)
    target = np.c_[np.sin(x), np.cos(x)]
    models, prediction, report = fit_reference_preserving_residual(
        z, dz, np.zeros_like(z), np.zeros_like(dz), np.ones(len(x)),
        np.zeros((len(x), 1)), target, training_indices=np.arange(len(x)),
        domain_indices=(x > 0).astype(int), permutations=[[0]],
        hidden_by_domain={0:2, 1:2}, partition_weights=weights,
        partition_weight_derivatives=derivatives, regularization=1.e-7,
        adam_steps=30, lbfgs_steps=1, least_squares_steps=150)
    assert report['smooth_partition_included_in_fit']
    assert np.max(abs(prediction-target)) < .01
    def evaluate(xx):
        w, dw = contact_weight_jets([[xx, -xx]], [[[1., -1.]]], width=.4)
        energy = 0.
        gradient = 0.
        for owner, model in models.items():
            e, g = model.jets([[xx]], [[[1.]]], [[0.]], [[[0.]]], [1.], [[0.]])
            energy += w[0, owner]*e.item()
            gradient += w[0, owner]*g.item()+dw[0, 0, owner]*e.item()
        return energy, gradient
    h = 1.e-5
    for xx in [-.3, 0., .3]:
        e, g = evaluate(xx)
        assert abs(g-(evaluate(xx+h)[0]-evaluate(xx-h)[0])/(2*h)) < 1.e-8


def test_expansion_preserves_fitted_energy_force_and_symmetry():
    from matrix_architect.neural_residual import ReferencePreservingNeuralResidual
    model = ReferencePreservingNeuralResidual([0., 0.], [1., 1.], hidden=3,
        permutations=[[0, 1], [1, 0]], outputs=2)
    with torch.no_grad():
        model.network[2].weight.copy_(torch.tensor([[.4, -.3, .2], [-.2, .1, .5]]))
        model.network[2].bias.copy_(torch.tensor([.1, -.3]))
    rng = np.random.default_rng(351)
    z = rng.normal(size=(4, 2))
    dz = rng.normal(size=(4, 3, 2))
    args = (z, dz, np.zeros_like(z), np.zeros_like(dz), np.ones(4), np.zeros((4, 3)))
    grown = model.expanded_hidden(5, seed=81)
    before = model.jets(*args)
    after = grown.jets(*args)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, atol=1.e-14, rtol=1.e-14)
    assert torch.count_nonzero(grown.network[2].weight[:, 3:]) == 0
    restored = ReferencePreservingNeuralResidual.from_dict(grown.to_dict())
    for a, b in zip(after, restored.jets(*args)):
        torch.testing.assert_close(a, b)
