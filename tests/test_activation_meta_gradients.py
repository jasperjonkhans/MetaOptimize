"""Float64 checks of the conditional trace and the standalone optimizer."""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from meta_optimize import ActivationMetaOptimize

DTYPE = torch.float64
WEIGHTS_0 = torch.tensor([0.8, 0.06, -0.65, 0.55, 0.9, -0.2], dtype=DTYPE)
COEFFICIENTS_0 = torch.zeros(2, 4, dtype=DTYPE)
ALPHA, ETA = 0.12, 0.08
BATCHES = (
    ((-1.1, 0.45, 1.65), (-0.3, 0.4, 0.9)),
    ((-0.8, 0.55, 1.95), (0.2, -0.1, 0.55)),
    ((-1.3, 0.3, 1.8), (0.7, -0.2, 0.1)),
    ((-0.9, 0.4, 1.75), (-0.4, 0.3, 0.7)),
)


def _activation(x, theta):
    assert x.detach().abs().min() > 0.1  # also check the perturbed replays
    features = torch.stack((x.tanh(), F.silu(x), F.gelu(x), x), dim=-1)
    return x.relu() + features @ theta


def _loss(w, theta, t):
    x, target = torch.tensor(BATCHES[t], dtype=DTYPE)
    hidden_1 = _activation(w[0] * x + w[1], theta[0])
    hidden_2 = _activation(w[2] * hidden_1 + w[3], theta[1])
    return (w[4] * hidden_2 + w[5] - target).square().mean() / 2


def _unroll_independent_slots(slots):
    w = WEIGHTS_0.clone().requires_grad_()
    losses, weights = [], [w]
    for t, theta in enumerate(slots.reshape(-1, *COEFFICIENTS_0.shape)):
        loss = _loss(w, theta, t)
        (g,) = torch.autograd.grad(loss, w, create_graph=True)
        w = w - ALPHA * g
        losses.append(loss)
        weights.append(w)
    return torch.stack(losses), torch.stack(weights)


def _dense_blocks(g, w, theta):
    rows = [torch.autograd.grad(g_i, (w, theta), retain_graph=True) for g_i in g]
    h, b = (torch.stack(block).reshape(w.numel(), -1) for block in zip(*rows))
    return h, b


def _check_conditional_trace(gamma):
    steps = len(BATCHES)
    n, m = WEIGHTS_0.numel(), COEFFICIENTS_0.numel()
    w, theta = WEIGHTS_0.clone(), COEFFICIENTS_0.clone()
    u = w.new_zeros(n, m)
    coefficients, weights, signals, traces = [], [w], [], []
    for t in range(steps):
        w, theta = w.detach().requires_grad_(), theta.detach().requires_grad_()
        g, direct = torch.autograd.grad(_loss(w, theta, t), (w, theta), create_graph=True)
        h, b = _dense_blocks(g, w, theta)
        assert b.abs().max() > 1e-3
        assert direct.abs().max() > 1e-3
        if t > 0 and gamma > 0:
            assert (h @ u).abs().max() > 1e-3
            assert (gamma * (u.T @ g)).abs().max() > 1e-3
        z = direct.detach().flatten() + gamma * (u.T @ g.detach())
        u = gamma * u - ALPHA * (gamma * (h @ u) + b)
        if gamma == 0:
            torch.testing.assert_close(z, direct.detach().flatten(), rtol=0, atol=0)
            torch.testing.assert_close(u, -ALPHA * b, rtol=0, atol=0)
        coefficients.append(theta.detach())
        w = w.detach() - ALPHA * g.detach()
        theta = theta.detach() - ETA * z.reshape_as(theta)
        weights.append(w)
        signals.append(z)
        traces.append(u)

    # Replay the realized values as one leaf, with no coefficient-update graph.
    slots = torch.cat([theta.flatten() for theta in coefficients]).requires_grad_()
    _, replay_weights = _unroll_independent_slots(slots)
    torch.testing.assert_close(replay_weights, torch.stack(weights), rtol=0, atol=0)
    loss_jacobian, weight_jacobian = torch.autograd.functional.jacobian(
        _unroll_independent_slots, slots,
    )
    loss_jacobian = loss_jacobian.reshape(steps, steps, m)
    weight_jacobian = weight_jacobian.reshape(steps + 1, n, steps, m)

    directions = (torch.linspace(-0.7, 0.8, m, dtype=DTYPE),
                  torch.tensor([1., 0., 0., -0.5, 0., -0.7, 0.2, 0.], dtype=DTYPE))
    exact_error = fd_error = 0.0
    epsilon = 1e-5
    for t, (z, next_u) in enumerate(zip(signals, traces)):
        decay = slots.new_tensor([gamma**(t - s) for s in range(t + 1)])
        oracle_z = decay @ loss_jacobian[t, :t + 1]
        oracle_u = (weight_jacobian[t + 1, :, :t + 1] * decay[:, None]).sum(dim=1)
        exact_error = max(exact_error, (z - oracle_z).abs().max().item(),
                          (next_u - oracle_u).abs().max().item())
        torch.testing.assert_close(z, oracle_z, rtol=0, atol=1e-12)
        torch.testing.assert_close(next_u, oracle_u, rtol=0, atol=1e-12)

        for direction in directions:
            perturbation = torch.zeros_like(slots).reshape(steps, m)
            perturbation[:t + 1] = decay[:, None] * direction
            shift = epsilon * perturbation.flatten()
            plus_loss, plus_w = _unroll_independent_slots(slots.detach() + shift)
            minus_loss, minus_w = _unroll_independent_slots(slots.detach() - shift)
            fd_z = (plus_loss[t] - minus_loss[t]) / (2 * epsilon)
            fd_u = (plus_w[t + 1] - minus_w[t + 1]) / (2 * epsilon)
            fd_error = max(fd_error, (z @ direction - fd_z).abs().item(),
                           (next_u @ direction - fd_u).abs().max().item())
            torch.testing.assert_close(z @ direction, fd_z, rtol=0, atol=1e-9)
            torch.testing.assert_close(next_u @ direction, fd_u, rtol=0, atol=1e-9)
    print(f'gamma={gamma:g}: max slot autodiff error={exact_error:.3e}, '
          f'max central difference error={fd_error:.3e}')


class TestActivationMetaGradients(unittest.TestCase):
    def test_conditional_trace(self):
        for gamma in (0.0, 0.7, 1.0):
            with self.subTest(gamma=gamma):
                _check_conditional_trace(gamma)


def _pack(tensors):
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def _parameters():
    # Include a transposed matrix, a vector, and a scalar in weight packing.
    weights = (WEIGHTS_0[:4].reshape(2, 2).T.contiguous().T,
               WEIGHTS_0[4:5].clone(), WEIGHTS_0[5].clone())
    coeffs = tuple(row.clone() for row in COEFFICIENTS_0)
    return tuple(torch.nn.Parameter(w) for w in weights), tuple(torch.nn.Parameter(c) for c in coeffs)


class TestActivationMetaOptimize(unittest.TestCase):
    def test_discounted_updates_and_trace_match_dense_reference(self):
        for gamma in (0.7, 1.0):
            with self.subTest(gamma=gamma):
                self._check_dense_reference(gamma)

    def _check_dense_reference(self, gamma):
        weights, coeffs = _parameters()
        opt = ActivationMetaOptimize(weights, coeffs, lr=ALPHA, meta_lr=ETA, discount=gamma)
        w, theta = WEIGHTS_0, COEFFICIENTS_0
        u = w.new_zeros(w.numel(), theta.numel())
        max_error = 0.0
        for t in range(len(BATCHES)):
            w, theta = w.detach().requires_grad_(), theta.detach().requires_grad_()
            g, d = torch.autograd.grad(_loss(w, theta, t), (w, theta), create_graph=True)
            h, b = _dense_blocks(g, w, theta)
            indirect = gamma * (u.T @ g.detach())
            u = gamma * u - ALPHA * (gamma * (h @ u) + b)
            w = w.detach() - ALPHA * g.detach()
            theta = theta.detach() - ETA * (d.detach() + indirect.reshape_as(theta))

            loss = _loss(_pack(weights), torch.stack(coeffs), t)
            with mock.patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as grad:
                observed_direct, observed_indirect = opt.step(loss)
            self.assertEqual(grad.call_count, 2)
            self.assertTrue(grad.call_args.kwargs['is_grads_batched'])
            if t == 0:
                torch.testing.assert_close(observed_indirect, torch.zeros_like(observed_indirect),
                                           atol=0, rtol=0)
                torch.testing.assert_close(opt._trace, -ALPHA * b.T, atol=1e-12, rtol=0)
                self.assertTrue((opt._trace.abs().amax(dim=1) > 1e-3).all())
            comparisons = ((observed_direct, d.detach().flatten()), (observed_indirect, indirect),
                           (opt._trace, u.T), (_pack(weights), w), (_pack(coeffs), theta.flatten()),
                           (_pack(p.grad for p in weights), g.detach()),
                           (_pack(p.grad for p in coeffs), d.detach().flatten()))
            for actual, expected in comparisons:
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
                max_error = max(max_error, (actual - expected).abs().max().item())
            for value in (observed_direct, observed_indirect, opt._trace,
                          *(p.grad for p in weights + coeffs)):
                self.assertFalse(value.requires_grad)
                self.assertIsNone(value.grad_fn)
            self.assertTrue(all(p.is_leaf for p in weights + coeffs))
        print(f'API gamma={gamma:g}: max dense recurrence error={max_error:.3e}')

    def test_zero_discount_matches_backprop_and_skips_second_derivatives(self):
        weights, coeffs = _parameters()
        bp_weights, bp_coeffs = _parameters()
        parameters, bp_parameters = weights + coeffs, bp_weights + bp_coeffs
        opt = ActivationMetaOptimize(weights, coeffs, lr=ALPHA, meta_lr=ETA, discount=0)
        sgd = torch.optim.SGD([{'params': bp_weights, 'lr': ALPHA},
                               {'params': bp_coeffs, 'lr': ETA}])
        for t in range(len(BATCHES)):
            sgd.zero_grad()
            _loss(_pack(bp_weights), torch.stack(bp_coeffs), t).backward()
            sgd.step()
            loss = _loss(_pack(weights), torch.stack(coeffs), t)
            with mock.patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as grad:
                direct, indirect = opt.step(loss)
            self.assertEqual(grad.call_count, 1)
            self.assertFalse(grad.call_args.kwargs['create_graph'])
            self.assertIsNone(opt._trace)
            torch.testing.assert_close(direct, _pack(p.grad for p in bp_coeffs), atol=0, rtol=0)
            torch.testing.assert_close(indirect, torch.zeros_like(indirect), atol=0, rtol=0)
            for actual, expected in zip(parameters, bp_parameters):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(actual.grad, expected.grad, atol=0, rtol=0)

    def test_constant_and_unused_partials(self):
        w, unused_w, c, other_c = (torch.nn.Parameter(torch.tensor(x, dtype=DTYPE))
                                    for x in (1., 2., 3., 4.))
        opt = ActivationMetaOptimize((w, unused_w), (c, other_c), lr=0.125,
                                     meta_lr=0.25, discount=0.5)
        unused_w.grad = torch.ones_like(unused_w)
        opt.step(w * c + 3 * other_c)
        torch.testing.assert_close(opt._trace, w.new_tensor([[-0.125, 0.], [0., 0.]]))
        self.assertEqual(unused_w.grad.item(), 0.)
        # The unused coefficient still gets indirect credit; curvature has no weight input.
        old_c = c.detach().clone()
        direct, indirect = opt.step(w + other_c.square())
        torch.testing.assert_close(direct, w.new_tensor([0., 6.5]))
        torch.testing.assert_close(indirect, w.new_tensor([-0.0625, 0.]))
        torch.testing.assert_close(c, old_c + 0.015625)
        self.assertEqual(c.grad.item(), 0.)
        self.assertEqual(w.grad.item(), 1.)
        trace = opt._trace
        opt.step(w + other_c)  # All first derivatives are constant or unused.
        torch.testing.assert_close(opt._trace, trace * 0.5)

    def test_curvature_error_does_not_update_parameters_grads_or_trace(self):
        weights, coeffs = _parameters()
        params = weights + coeffs
        opt = ActivationMetaOptimize(weights, coeffs, lr=ALPHA, meta_lr=ETA, discount=0.7)
        opt.step(_loss(_pack(weights), torch.stack(coeffs), 0))
        before = [p.detach().clone() for p in params]
        grads = [p.grad for p in params]
        trace = opt._trace
        grad = torch.autograd.grad

        def fail_batched_grad(*args, **kwargs):
            if kwargs.get('is_grads_batched'):
                raise RuntimeError('curvature failed')
            return grad(*args, **kwargs)

        with mock.patch.object(torch.autograd, 'grad', side_effect=fail_batched_grad):
            with self.assertRaisesRegex(RuntimeError, 'curvature failed'):
                opt.step(_loss(_pack(weights), torch.stack(coeffs), 1))
        self.assertIs(opt._trace, trace)
        for p, value, grad in zip(params, before, grads):
            torch.testing.assert_close(p, value, atol=0, rtol=0)
            self.assertIs(p.grad, grad)

    def test_constructor_rejects_internally_overlapping_coefficients(self):
        (w, *_), _ = _parameters()
        overlapping = (w.new_ones(1).expand(2), w.new_ones(3).as_strided((2, 2), (1, 1)))
        for coeff in overlapping:
            with self.subTest(strides=coeff.stride()), self.assertRaisesRegex(ValueError, 'non-overlapping'):
                ActivationMetaOptimize([w], [coeff.requires_grad_()], lr=ALPHA,
                                       meta_lr=ETA, discount=0.7)

    def test_rejects_invalid_parameters_and_config(self):
        (w, *_), (c, _) = _parameters()
        cfg = {'lr': ALPHA, 'meta_lr': ETA, 'discount': 0.7}
        for key, value in (('lr', float('inf')), ('meta_lr', float('nan')), ('lr', -1.),
                           ('discount', -0.1), ('discount', 1.1), ('discount', True)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                ActivationMetaOptimize([w], [c], **{**cfg, key: value})
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            ActivationMetaOptimize([w], [w.detach().requires_grad_()], **cfg)
        with self.assertRaisesRegex(ValueError, 'duplicates'):
            ActivationMetaOptimize([w, w], [c], **cfg)
        buffer = bytearray(24)
        left, right = [torch.frombuffer(buffer, dtype=DTYPE, count=2, offset=offset).requires_grad_()
                       for offset in (0, 8)]
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            ActivationMetaOptimize([left], [right], **cfg)
        with self.assertRaisesRegex(ValueError, 'trainable leaves'):
            ActivationMetaOptimize([w + 1], [c], **cfg)
        with self.assertRaisesRegex(ValueError, 'dtype and device'):
            ActivationMetaOptimize([w], [torch.nn.Parameter(c.float())], **cfg)
