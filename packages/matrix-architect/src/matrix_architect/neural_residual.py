"""Bounded-descriptor neural PES residual with an exact reference subtraction.

Coordinate construction, fragment ownership, the reference curve and the
resident analytic potential remain with their existing owners. This optional
module requires PyTorch only when explicitly imported. No electronic data are
acquired and no fitted model is declared physically qualified here.
"""

import numpy as np
import torch


def _network(inputs, hidden, outputs=1):
    return torch.nn.Sequential(
        torch.nn.Linear(inputs, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, outputs)
    ).double()


class ReferencePreservingNeuralResidual(torch.nn.Module):
    """w * mean_P [N(P z) - N(P z_ref)] for supplied invariant descriptors.

    Finite bounded descriptors and a bounded envelope that decays faster than
    the retained analytic tail preserve that tail. Reference subtraction keeps
    the complete declared reference path unchanged, including its tangential
    derivative. It does not guarantee the absence of additional finite-range
    stationary points: those require separate physical checks.
    """

    def __init__(
        self,
        center,
        scales,
        *,
        hidden=8,
        permutations=None,
        energy_scale_hartree=0.01,
        seed=7,
        outputs=1,
    ):
        super().__init__()
        center, scales = np.asarray(center, float), np.asarray(scales, float)
        if (
            center.ndim != 1
            or not len(center)
            or scales.shape != center.shape
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(scales))
            or np.any(scales <= 0)
            or not isinstance(hidden, int)
            or hidden < 1
            or not np.isfinite(energy_scale_hartree)
            or energy_scale_hartree <= 0
            or not isinstance(outputs, int)
            or outputs < 1
        ):
            raise ValueError("finite descriptor normalization and positive model sizes required")
        if permutations is None:
            permutations = [list(range(len(center)))]
        permutations = np.asarray(permutations)
        if (
            permutations.ndim != 2
            or not len(permutations)
            or permutations.dtype.kind not in "iu"
            or any(sorted(row) != list(range(len(center))) for row in permutations)
        ):
            raise ValueError("complete descriptor permutations required")
        permutations = np.unique(permutations, axis=0)
        group = {tuple(row) for row in permutations}
        if tuple(range(len(center))) not in group or any(
            tuple(a[b]) not in group for a in permutations for b in permutations
        ):
            raise ValueError("descriptor permutations must form a closed group")
        # Symmetry averaging must also commute with descriptor normalization.
        if any(
            not np.allclose(center[row], center) or not np.allclose(scales[row], scales)
            for row in permutations
        ):
            raise ValueError("normalization must respect supplied descriptor symmetry")
        self.register_buffer("center", torch.tensor(center))
        self.register_buffer("scales", torch.tensor(scales))
        self.register_buffer("permutations", torch.tensor(permutations, dtype=torch.long))
        self.energy_scale_hartree = float(energy_scale_hartree)
        self.hidden = hidden
        self.outputs = outputs
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.network = _network(len(center), hidden, outputs)
        torch.nn.init.zeros_(self.network[-1].weight)
        torch.nn.init.zeros_(self.network[-1].bias)

    def _values_and_derivatives(self, z):
        # Explicit one-hidden-layer reduction avoids nested differentiation of
        # energies during force fitting, while retaining parameter derivatives.
        first, last = self.network[0], self.network[2]
        values = torch.zeros((len(z), self.outputs), dtype=z.dtype, device=z.device)
        derivatives = torch.zeros(
            (len(z), self.outputs, z.shape[1]), dtype=z.dtype, device=z.device
        )
        for p in self.permutations:
            x = (z[:, p] - self.center) / self.scales
            h = torch.tanh(x @ first.weight.T + first.bias)
            values = values + h @ last.weight.T + last.bias
            local = (
                torch.einsum("nh,ch,hp->ncp", 1 - h * h, last.weight, first.weight) / self.scales
            )
            derivatives = derivatives + local[:, :, torch.argsort(p)]
        scale = self.energy_scale_hartree / len(self.permutations)
        if self.outputs == 1:
            return scale * values[:, 0], scale * derivatives[:, 0]
        return scale * values, scale * derivatives

    def forward(self, *args):
        return self.jets(*args)

    def jets(
        self,
        descriptors,
        descriptor_derivatives,
        reference_descriptors,
        reference_derivatives,
        envelope,
        envelope_derivatives,
    ):
        """Return energies and derivatives in the caller's declared directions.

        All derivatives use the same direction units; for Cartesian coordinates
        the intended convention is Hartree/bohr. Reference derivatives include
        the reference-map chain rule, rather than holding the reference fixed.
        Input tensors are not detached, retaining higher coordinate derivatives.
        """
        tensor = lambda a: (
            a.to(dtype=torch.float64)
            if torch.is_tensor(a)
            else torch.as_tensor(a, dtype=torch.float64)
        )
        z, dz, ref, dr, w, dw = map(
            tensor,
            (
                descriptors,
                descriptor_derivatives,
                reference_descriptors,
                reference_derivatives,
                envelope,
                envelope_derivatives,
            ),
        )
        if (
            z.ndim != 2
            or z.shape[1] != len(self.center)
            or ref.shape != z.shape
            or dz.ndim != 3
            or dz.shape[0] != len(z)
            or dz.shape[2] != z.shape[1]
            or dr.shape != dz.shape
            or w.shape != (len(z),)
            or dw.shape != dz.shape[:2]
            or any(not bool(torch.isfinite(a).all()) for a in (z, dz, ref, dr, w, dw))
        ):
            raise ValueError("matching finite descriptor/reference/envelope jets required")
        values, first = self._values_and_derivatives(z)
        reference, ref_first = self._values_and_derivatives(ref)
        difference = values - reference
        if self.outputs == 1:
            derivative = torch.einsum("np,nkp->nk", first, dz) - torch.einsum(
                "np,nkp->nk", ref_first, dr
            )
            return w * difference, dw * difference[:, None] + w[:, None] * derivative
        derivative = torch.einsum("ncp,nkp->nkc", first, dz) - torch.einsum(
            "ncp,nkp->nkc", ref_first, dr
        )
        return w[:, None] * difference, dw[:, :, None] * difference[:, None, :] + w[
            :, None, None
        ] * derivative

    def to_dict(self):
        return dict(
            schema="matrix.neural-reference-residual.v1",
            energy_scale_hartree=self.energy_scale_hartree,
            hidden=self.hidden,
            outputs=self.outputs,
            state={
                key: value.detach().cpu().numpy().tolist()
                for key, value in self.state_dict().items()
            },
            physical_shape_qualified=False,
        )

    def expanded_hidden(self, hidden, *, seed=7):
        """Add hidden units without changing E/G or discarding a fitted state.

        New units have zero output weights. Their input parameters are seeded
        normally, so subsequent fitting can activate them. Normalization,
        symmetry, reference subtraction and all existing parameters are kept.
        """
        if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < self.hidden:
            raise ValueError("expanded hidden size must retain every existing unit")
        grown = type(self)(
            self.center.detach().cpu().numpy(), self.scales.detach().cpu().numpy(),
            hidden=hidden, permutations=self.permutations.detach().cpu().numpy(),
            energy_scale_hartree=self.energy_scale_hartree, seed=seed,
            outputs=self.outputs).to(self.center.device)
        with torch.no_grad():
            grown.network[0].weight[:self.hidden].copy_(self.network[0].weight)
            grown.network[0].bias[:self.hidden].copy_(self.network[0].bias)
            grown.network[2].weight[:, :self.hidden].copy_(self.network[2].weight)
            grown.network[2].weight[:, self.hidden:].zero_()
            grown.network[2].bias.copy_(self.network[2].bias)
        return grown

    @classmethod
    def from_dict(cls, payload):
        if payload.get("schema") != "matrix.neural-reference-residual.v1":
            raise ValueError("unsupported neural residual format")
        state = payload["state"]
        model = cls(
            state["center"],
            state["scales"],
            hidden=payload["hidden"],
            permutations=state["permutations"],
            energy_scale_hartree=payload["energy_scale_hartree"],
            outputs=payload.get("outputs", 1),
        )
        expected = model.state_dict()
        if set(state) != set(expected):
            raise ValueError("neural residual state is incomplete")
        tensors = {key: torch.as_tensor(state[key], dtype=expected[key].dtype) for key in expected}
        if any(
            tensors[key].shape != expected[key].shape
            or not bool(torch.isfinite(tensors[key]).all())
            for key in tensors
        ):
            raise ValueError("finite compatible neural residual parameters required")
        model.load_state_dict(tensors)
        return model


def scaled_component_residual(log_value, log_derivative, component, bound=3.0):
    """Positive bounded multiplier of an existing signed analytic component.

    An anchored log correction retains its reference value and an envelope
    decaying at separation retains the component's original asymptote. A
    bounded positive multiplier preserves the sign and any divergent core;
    it is not a certificate for the count of finite-range stationary points.
    """
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("positive finite logarithmic bound required")
    prior = torch.as_tensor(component, dtype=torch.float64)
    expected = (len(log_value), log_derivative.shape[1] + 1) + tuple(log_value.shape[1:])
    if prior.shape != expected or not bool(torch.isfinite(prior).all()):
        raise ValueError("matching finite component energy and derivative jets required")
    tangent = torch.tanh(log_value / bound)
    log = bound * tangent
    derivative = (1 - tangent * tangent)[:, None] * log_derivative
    change = torch.expm1(log)
    energy = prior[:, 0] * change
    gradient = (
        prior[:, 1:] * change[:, None] + prior[:, 0, None] * torch.exp(log)[:, None] * derivative
    )
    if energy.ndim == 2:
        return energy.sum(dim=-1), gradient.sum(dim=-1)
    return energy, gradient


def fit_reference_preserving_residual(
    descriptors,
    descriptor_derivatives,
    reference_descriptors,
    reference_derivatives,
    envelope,
    envelope_derivatives,
    residual_observations,
    *,
    training_indices,
    domain_indices,
    permutations,
    hidden_by_domain,
    row_weights=None,
    energy_scale_hartree=0.01,
    regularization=1e-5,
    adam_steps=1000,
    lbfgs_steps=1000,
    callback=None,
    least_squares_steps=0,
    initial_models=None,
    component_observations=None,
    partition_weights=None,
    partition_weight_derivatives=None,
):
    """Fit retained E/G observations only, with supplied disjoint domain ownership.

    Normalization and all optimization use retained configurations exclusively.
    Adjacent domains require a shared model or separately qualified boundary
    matching; ownership alone does not certify continuity. Supplying normalized
    partition weights and their derivatives fits the smooth sum jointly, using
    all retained observations for the shared normalization of local models.
    No validation metric or production promotion is performed. The caller must
    qualify the resident reference curve separately: an anchored correction
    cannot repair a reference error without changing that reference.
    """
    arrays = [
        np.asarray(a, float)
        for a in (
            descriptors,
            descriptor_derivatives,
            reference_descriptors,
            reference_derivatives,
            envelope,
            envelope_derivatives,
            residual_observations,
        )
    ]
    z, dz, ref, dr, w, dw, y = arrays
    n = len(z)
    train = np.asarray(training_indices)
    domain = np.asarray(domain_indices)
    perms = np.asarray(permutations)
    weights = np.ones_like(y) if row_weights is None else np.asarray(row_weights, float)
    if (
        z.ndim != 2
        or dz.ndim != 3
        or dz.shape[0] != n
        or dz.shape[2] != z.shape[1]
        or ref.shape != z.shape
        or dr.shape != dz.shape
        or w.shape != (n,)
        or dw.shape != dz.shape[:2]
        or y.shape != (n, dz.shape[1] + 1)
        or train.ndim != 1
        or not len(train)
        or train.dtype.kind not in "iu"
        or len(set(train)) != len(train)
        or np.any(train < 0)
        or np.any(train >= n)
        or domain.shape != (n,)
        or domain.dtype.kind not in "iu"
        or np.any(domain < 0)
        or weights.shape != y.shape
        or np.any(weights <= 0)
        or any(not np.all(np.isfinite(a)) for a in (*arrays, weights))
        or regularization <= 0
        or not np.isfinite(regularization)
        or not isinstance(adam_steps, int)
        or adam_steps < 0
        or not isinstance(lbfgs_steps, int)
        or lbfgs_steps < 1
        or not isinstance(least_squares_steps, int)
        or least_squares_steps < 0
    ):
        raise ValueError(
            "finite compatible retained E/G observations and disjoint domain owners required"
        )
    if (
        perms.ndim != 2
        or perms.shape[1] != z.shape[1]
        or perms.dtype.kind not in "iu"
        or not len(perms)
        or any(sorted(p) != list(range(z.shape[1])) for p in perms)
    ):
        raise ValueError("complete integer descriptor permutations required")
    if initial_models is not None and set(initial_models) != set(map(int, np.unique(domain))):
        raise ValueError("checkpoint domains differ from the declared ownership")
    owners = list(map(int, np.unique(domain)))
    blended = partition_weights is not None
    if blended != (partition_weight_derivatives is not None):
        raise ValueError("partition values and derivatives must be supplied together")
    if blended:
        pw, pdw = map(lambda a: np.asarray(a, float),
                      (partition_weights, partition_weight_derivatives))
        if (pw.shape != (n, len(owners)) or pdw.shape != (n, dz.shape[1], len(owners))
                or not np.all(np.isfinite(pw)) or not np.all(np.isfinite(pdw))
                or np.any(pw < 0) or not np.allclose(pw.sum(1), 1., atol=1.e-12, rtol=0)
                or not np.allclose(pdw.sum(2), 0., atol=1.e-10, rtol=0)):
            raise ValueError("normalized nonnegative partition weights and derivative jets required")
    components = (
        None if component_observations is None else np.asarray(component_observations, float)
    )
    if components is not None and (
        components.shape[:2] != y.shape
        or components.ndim not in (2, 3)
        or not np.all(np.isfinite(components))
        or (components.ndim == 3 and not components.shape[2])
    ):
        raise ValueError("matching finite analytic component E/G required")
    outputs = components.shape[2] if components is not None and components.ndim == 3 else 1
    models = {}
    sets = {}
    parameters = []
    for owner in np.unique(domain):
        take = train if blended else train[domain[train] == owner]
        if not len(take) or int(owner) not in hidden_by_domain:
            raise ValueError(
                "every declared domain needs retained observations and an explicit model size"
            )
        augmented = np.concatenate([z[take][:, p] for p in perms])
        center = augmented.mean(0)
        scales = np.maximum(augmented.std(0), 0.03)
        model = ReferencePreservingNeuralResidual(
            center,
            scales,
            hidden=hidden_by_domain[int(owner)],
            permutations=perms,
            energy_scale_hartree=energy_scale_hartree,
            seed=7 + int(owner),
            outputs=outputs,
        )
        if initial_models is not None:
            if int(owner) not in initial_models:
                raise ValueError("a retained checkpoint is required for every domain")
            restored = ReferencePreservingNeuralResidual.from_dict(initial_models[int(owner)])
            if (
                restored.outputs != model.outputs
                or restored.hidden != model.hidden
                or not torch.equal(restored.permutations, model.permutations)
                or not torch.allclose(restored.center, model.center)
                or not torch.allclose(restored.scales, model.scales)
                or restored.energy_scale_hartree != model.energy_scale_hartree
            ):
                raise ValueError(
                    "checkpoint normalization or architecture differs from the declared retained fit"
                )
            model = restored
        models[int(owner)] = model
        sets[int(owner)] = take
        parameters.extend(model.parameters())

    def transform(energy, gradient, take):
        if components is not None:
            return scaled_component_residual(energy, gradient, components[take])
        return energy, gradient

    def weighted_observation(energy, gradient, take, owner):
        if blended:
            column = owners.index(owner)
            value = torch.as_tensor(pw[take, column])
            derivative = torch.as_tensor(pdw[take, :, column])
            gradient = value[:, None]*gradient+energy[:, None]*derivative
            energy = value*energy
        return torch.cat((energy[:, None], gradient), dim=1)

    calls = 0

    def loss_function():
        nonlocal calls
        loss = torch.zeros((), dtype=torch.float64)
        combined = torch.zeros((len(train), y.shape[1]), dtype=torch.float64)
        for owner, model in models.items():
            take = sets[owner]
            energy, gradient = model.jets(z[take], dz[take], ref[take], dr[take], w[take], dw[take])
            energy, gradient = transform(energy, gradient, take)
            predicted = weighted_observation(energy, gradient, take, owner)
            if blended:
                combined = combined+predicted
            else:
                error = (predicted - torch.as_tensor(y[take])) * torch.as_tensor(weights[take])
                loss = loss + torch.sum(error * error) / (len(train) * y.shape[1])
        if blended:
            error = (combined-torch.as_tensor(y[train]))*torch.as_tensor(weights[train])
            loss = loss+torch.sum(error*error)/(len(train)*y.shape[1])
        loss = loss + regularization * sum(torch.sum(p * p) for p in parameters) / sum(
            p.numel() for p in parameters
        )
        calls += 1
        if callback is not None and calls % 200 == 0:
            callback(calls, float(loss.detach()), models)
        return loss

    adam = torch.optim.Adam(parameters, lr=0.01)
    for _ in range(adam_steps):
        adam.zero_grad()
        loss = loss_function()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1000.0)
        adam.step()
    numerical_report = {}
    if least_squares_steps:
        from scipy.optimize import least_squares

        layout = {}
        offset = 0
        for owner, model in models.items():
            layout[owner] = {}
            for name, p in model.named_parameters():
                layout[owner][name] = (slice(offset, offset + p.numel()), p.shape)
                offset += p.numel()

        def residual(theta):
            parts = []
            combined = torch.zeros((len(train), y.shape[1]), dtype=torch.float64)
            for owner, model in models.items():
                take = sets[owner]
                state = {
                    name: theta[sl].reshape(shape) for name, (sl, shape) in layout[owner].items()
                }
                e, g = torch.func.functional_call(
                    model, state, (z[take], dz[take], ref[take], dr[take], w[take], dw[take])
                )
                e, g = transform(e, g, take)
                predicted = weighted_observation(e, g, take, owner)
                if blended:
                    combined = combined+predicted
                else:
                    error = (predicted-torch.as_tensor(y[take]))*torch.as_tensor(weights[take])
                    parts.append(error.ravel()/np.sqrt(len(train)*y.shape[1]))
            if blended:
                error = (combined-torch.as_tensor(y[train]))*torch.as_tensor(weights[train])
                parts.append(error.ravel()/np.sqrt(len(train)*y.shape[1]))
            parts.append(np.sqrt(regularization / offset) * theta)
            return torch.cat(parts)

        jacobian = torch.func.jacfwd(residual)
        initial = torch.nn.utils.parameters_to_vector(parameters).detach().numpy()
        # Independent finite parameter displacement verifies the actual fitted
        # E/G residual Jacobian before the trust-region optimization is used.
        direction = np.random.default_rng(71).normal(size=offset)
        direction /= np.linalg.norm(direction)
        tensor = lambda a: torch.as_tensor(a, dtype=torch.float64)
        analytic = jacobian(tensor(initial)).detach().numpy() @ direction
        h = 1e-6
        numeric = (
            residual(tensor(initial + h * direction)) - residual(tensor(initial - h * direction))
        ).detach().numpy() / (2 * h)
        difference = float(np.linalg.norm(analytic - numeric) / max(np.linalg.norm(numeric), 1e-12))
        if difference > 1e-4:
            raise ValueError("neural E/G parameter Jacobian failed its independent check")
        evaluations = 0

        def scipy_residual(a):
            nonlocal evaluations
            result = residual(tensor(a)).detach().numpy()
            evaluations += 1
            if callback is not None and evaluations % 200 == 0:
                torch.nn.utils.vector_to_parameters(tensor(a.copy()), parameters)
                callback(calls + evaluations, float(result @ result), models)
            return result

        solve = least_squares(
            scipy_residual,
            initial,
            jac=lambda a: jacobian(tensor(a)).detach().numpy(),
            method="lm",
            max_nfev=least_squares_steps,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        torch.nn.utils.vector_to_parameters(tensor(solve.x), parameters)
        numerical_report = dict(
            least_squares_converged=bool(solve.success),
            least_squares_message=str(solve.message),
            least_squares_evaluations=int(solve.nfev),
            parameter_jacobian_relative_error=difference,
        )
        for p in parameters:
            p.grad = None
        final = loss_function()
        final.backward()
    else:
        optimizer = torch.optim.LBFGS(
            parameters,
            lr=1.0,
            max_iter=lbfgs_steps,
            max_eval=2 * lbfgs_steps,
            tolerance_grad=1e-8,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
            history_size=40,
        )

        def closure():
            optimizer.zero_grad()
            loss = loss_function()
            loss.backward()
            return loss

        optimizer.step(closure)
        final = closure()
    prediction = np.zeros_like(y) if blended else np.empty_like(y)
    for owner, model in models.items():
        take = np.arange(n) if blended else np.flatnonzero(domain == owner)
        energy, gradient = model.jets(z[take], dz[take], ref[take], dr[take], w[take], dw[take])
        energy, gradient = transform(energy, gradient, take)
        observed = weighted_observation(energy, gradient, take, owner).detach().numpy()
        if blended:
            prediction += observed
        else:
            prediction[take] = observed
    return (
        models,
        prediction,
        dict(
            training_loss=float(final.detach()),
            evaluations=calls,
            optimizer_gradient_max=float(max(torch.max(abs(p.grad)).item() for p in parameters)),
            parameters=sum(p.numel() for p in parameters),
            retained_configuration_count=len(train),
            normalization_uses_training_only=True,
            excluded_targets_used_for_fit=False,
            qualified=False,
            physical_shape_qualified=False,
            positive_component_scaling=components is not None,
            smooth_partition_included_in_fit=blended,
            **numerical_report,
        ),
    )
