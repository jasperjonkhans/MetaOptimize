"""Float64 checks of the conditional activation trace, not an optimizer test."""

import unittest

import torch
import torch.nn.functional as F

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


def _check_conditional_trace(gamma):
    steps = len(BATCHES)
    n, m = WEIGHTS_0.numel(), COEFFICIENTS_0.numel()
    w, theta = WEIGHTS_0.clone(), COEFFICIENTS_0.clone()
    u = w.new_zeros(n, m)
    coefficients, weights, signals, traces = [], [w], [], []
    for t in range(steps):
        w, theta = w.detach().requires_grad_(), theta.detach().requires_grad_()
        g, direct = torch.autograd.grad(_loss(w, theta, t), (w, theta), create_graph=True)
        rows = [torch.autograd.grad(g_i, (w, theta), retain_graph=True) for g_i in g]
        h, b = (torch.stack(block).reshape(n, -1) for block in zip(*rows))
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
