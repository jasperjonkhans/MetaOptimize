"""Interval HF reconstruction, with scalar oracles independent of the implementation."""
import copy
import io
import math
from unittest import mock

import pytest
import torch

from meta_optimize import MetaOptimize
from test_package_optimizer import ADAPTIVE_METAS, BASES, METAS, assert_tree_equal, scalar_rule


def reconstruct(h, movement, a, n):
    return a**n * h + sum(a**j for j in range(n)) / n * movement if n else h


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', ADAPTIVE_METAS)
@pytest.mark.parametrize('k', [1, 2, 4])
def test_interval_scalar_oracle_and_same_model_signal(base, meta, k):
    p = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    opt = MetaOptimize([p], base=base, meta=meta, update_interval=k,
                       alpha0=.1, meta_stepsize=.07, gamma=.8, weight_decay=.2,
                       b1=.5, b2=.25, c1=.7, meta_b1=.6, meta_b2=.4, meta_c1=.7, eps=.01)
    opt.state[p]['h'].fill_(.3)
    w, start, h, m, v, beta, M, V = 1., 1., .3, 0., 0., math.log(.1), 0., 0.
    for t in range(1, 3 * k + 2):
        # A real loss gradient evaluated at the current (pre-base-update) weights.
        target = (-1.)**t * .5
        opt.zero_grad()
        ((p - target).square() / 2).backward()
        g = w - target
        alpha = math.exp(beta)
        a = .8 * (1 - .2 * alpha)
        boundary = t % k == 0
        if boundary:
            z = reconstruct(h, w - start, a, k - 1) * g
        direction, m, v = scalar_rule(base, g, m, v, t, .5, .25, .7, .01)
        delta = -alpha * (direction + .2 * w)
        w += delta
        if boundary:
            h = a * h + delta if k == 1 else reconstruct(h, w - start, a, k)
            start = w
            direction, M, V = scalar_rule(meta, z, M, V, t, .6, .4, .7, .01)
            beta -= .07 * direction
        before = opt.state_dict()
        with mock.patch.object(opt, '_meta_update', wraps=opt._meta_update) as update:
            opt.step()
        assert update.call_count == int(boundary)
        if boundary:
            assert update.call_args.args[1].item() == pytest.approx(z, abs=1e-12)
        else:
            assert_tree_equal(before['meta_state'], opt.meta_state)
            assert_tree_equal(before['state'][0]['h'], opt.state[p]['h'])
        assert p.item() == pytest.approx(w, abs=1e-12)
        for key, expected in [('m', m), ('v', v), ('h', h)]:
            assert opt.state[p][key].item() == pytest.approx(expected, abs=1e-12)
        for key, expected in [('beta', beta), ('m', M), ('v', V)]:
            assert opt.meta_state[0][key].item() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize('k', [2, 3, 8, 17])
@pytest.mark.parametrize('decay', [0., 1e-14, .2, 1., 2., 3.])
def test_geometric_factor_limits_and_signed_contraction(k, decay):
    p = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    opt = MetaOptimize([p], base='SGD', meta='Lion', meta_stepsize=0., alpha0=1.,
                       gamma=1., weight_decay=decay, update_interval=k)
    opt.state[p]['h'].fill_(.7)
    a = 1 - decay
    for _ in range(2):
        start, h = p.item(), opt.state[p]['h'].item()
        for t in range(k):
            p.grad = torch.tensor((-1.)**t * (t + 1) / k, dtype=p.dtype)
            opt.step()
        expected = reconstruct(h, p.item() - start, a, k)
        assert opt.state[p]['h'].item() == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', ['Lion', 'fixed'])
def test_base_training_is_unchanged_every_step(base, meta):
    p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
    q = torch.nn.Parameter(p.detach().clone())
    regular = MetaOptimize([p], base=base, meta=meta, meta_stepsize=0., weight_decay=.2)
    interval = MetaOptimize([q], base=base, meta=meta, meta_stepsize=0., weight_decay=.2, update_interval=3)
    for _ in range(10):
        for opt in (regular, interval):
            opt.zero_grad()
            opt.params[0].square().sum().backward()
            opt.step()
        assert_tree_equal(p, q)
        if meta == 'fixed':
            assert_tree_equal(regular.base_optimizer.state_dict(), interval.base_optimizer.state_dict())
            assert interval.meta_state == []
            assert all(not {'h', 'weight_start', 'interval_steps'} & state.keys()
                       for state in interval.state.values())
        else:
            for key in ('m', 'v'):
                assert_tree_equal(regular.state[p][key], interval.state[q][key])


def test_uniform_movement_matches_exact_recurrence_without_resetting_trace():
    ps = [torch.nn.Parameter(torch.tensor(2., dtype=torch.float64)) for _ in range(2)]
    opts = [MetaOptimize([p], base='SGD', meta='Lion', meta_stepsize=0., gamma=.8, alpha0=.25,
                         update_interval=k) for p, k in zip(ps, [1, 3])]
    for opt in opts:
        opt.state[opt.params[0]]['h'].fill_(.5)
    for t in range(1, 10):
        for p, opt in zip(ps, opts):
            p.grad = torch.ones_like(p)
            opt.step()
        if t % 3 == 0:
            torch.testing.assert_close(opts[0].state[ps[0]]['h'], opts[1].state[ps[1]]['h'], rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('blocks', ['scalar', 'layerwise', [2, 1]])
def test_missing_gradients_flush_only_pending_motion_at_global_boundaries(blocks):
    ps = [torch.nn.Parameter(torch.tensor(1., dtype=torch.float64)) for _ in range(3)]
    opt = MetaOptimize(ps, base='SGD', meta='Lion', meta_stepsize=0., alpha0=.1, gamma=.8,
                       weight_decay=.2, update_interval=3, stepsize_blocks=blocks)
    for p in ps:
        opt.state[p]['h'].fill_(.5)
    starts, old_h, counts = [1.] * 3, [.5] * 3, [0] * 3
    masks = [(True, True, False), (False, True, False), (False, True, False),
             (True, False, False), (True, False, False), (True, False, False)]
    for t, mask in enumerate(masks, 1):
        before = opt.state_dict()
        for p, active in zip(ps, mask):
            p.grad = torch.ones_like(p) if active else None
        opt.step()
        for i, active in enumerate(mask):
            counts[i] += int(active)
            if t % 3 == 0:
                old_h[i] = reconstruct(old_h[i], ps[i].item() - starts[i], .8 * .98, counts[i])
                starts[i], counts[i] = ps[i].item(), 0
            assert opt.state[ps[i]]['h'].item() == pytest.approx(old_h[i], abs=1e-14)
        assert_tree_equal(before['state'][2], opt.state[ps[2]])
        opt.zero_grad()
        frozen = opt.state_dict()
        opt.step()  # No gradients means no base clock or interval progress.
        assert_tree_equal(frozen, opt.state_dict())
    assert opt.step_count == 6


@pytest.mark.parametrize('blocks', ['scalar', 'layerwise', [2, 1]])
def test_partial_blocks_use_current_gradients_and_carry_trace_across_rate_changes(blocks):
    ps = [torch.nn.Parameter(torch.tensor(1., dtype=torch.float64)) for _ in range(3)]
    opt = MetaOptimize(ps, base='SGD', meta='Lion', alpha0=.1, meta_stepsize=.2,
                       gamma=.8, weight_decay=.2, update_interval=3, stepsize_blocks=blocks)
    sizes = [3] if blocks == 'scalar' else [1, 1, 1] if blocks == 'layerwise' else blocks
    groups, offset = [], 0
    for size in sizes:
        groups.append(list(range(offset, offset + size)))
        offset += size
    h, start, counts = [.5] * 3, [1.] * 3, [0] * 3
    for p in ps:
        opt.state[p]['h'].fill_(.5)
    masks = [(True, True, False), (False, True, False), (False, True, False),
             (True, True, False), (True, False, True), (True, False, False)]
    for t, mask in enumerate(masks, 1):
        old = opt.state_dict()
        for p, active in zip(ps, mask):
            p.grad = p.detach().clone() if active else None
        expected_z = {}
        for b, indices in enumerate(groups):
            alpha = old['meta_state'][b]['beta'].exp().item()
            a = .8 * (1 - .2 * alpha)
            expected_z[b] = sum(reconstruct(h[i], ps[i].item() - start[i], a, counts[i]) * ps[i].grad.item()
                                for i in indices if mask[i])
        with mock.patch.object(opt, '_meta_update', wraps=opt._meta_update) as update:
            opt.step()
        calls = iter(update.call_args_list)
        for b, indices in enumerate(groups):
            alpha = old['meta_state'][b]['beta'].exp().item()
            a = .8 * (1 - .2 * alpha)
            for i in indices:
                counts[i] += int(mask[i])
                if t % 3 == 0:
                    h[i] = reconstruct(h[i], ps[i].item() - start[i], a, counts[i])
                    start[i], counts[i] = ps[i].item(), 0
                assert opt.state[ps[i]]['h'].item() == pytest.approx(h[i], abs=1e-14)
            if t % 3 == 0 and any(mask[i] for i in indices):
                assert next(calls).args[1].item() == pytest.approx(expected_z[b], abs=1e-14)
            else:
                assert_tree_equal(old['meta_state'][b], opt.meta_state[b])
        assert next(calls, None) is None


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', METAS)
def test_mid_interval_checkpoint_resume_restores_snapshot_and_configuration(base, meta):
    ps = [torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64)) for _ in range(2)]
    opt = MetaOptimize(ps, base=base, meta=meta, update_interval=3,
                       stepsize_blocks='layerwise', weight_decay=.2)

    def advance(optimizer, t):
        optimizer.zero_grad()
        for i, p in enumerate(optimizer.params):
            if (t + i) % 4 != 0:
                p.square().sum().backward()
        optimizer.step()

    for t in range(1, 6):
        advance(opt, t)
    buffer = io.BytesIO()
    torch.save(opt.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    frozen = copy.deepcopy(saved)
    resumed = MetaOptimize([torch.nn.Parameter(p.detach().clone()) for p in ps],
                           stepsize_blocks='layerwise')
    resumed.load_state_dict(saved)
    assert resumed.update_interval == 3
    assert_tree_equal(saved, resumed.state_dict())
    for t in range(6, 13):
        advance(opt, t)
        advance(resumed, t)
        for p, q in zip(opt.params, resumed.params):
            assert_tree_equal(p, q)
        assert_tree_equal(opt.state_dict(), resumed.state_dict())
    assert_tree_equal(saved, frozen)


@pytest.mark.parametrize('k', [1, 2, 1000])
def test_constant_storage_no_graph_or_history(k):
    p = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
    opt = MetaOptimize([p], update_interval=k)
    expected_tensors = 3 if k == 1 else 4
    for _ in range(7):
        opt.zero_grad()
        p.square().sum().backward()
        with mock.patch('torch.autograd.grad', side_effect=AssertionError('implicit differentiation')):
            opt.step()
        state = opt.state[p]
        tensors = [v for v in state.values() if isinstance(v, torch.Tensor)]
        assert len(tensors) == expected_tensors
        assert all(v.grad_fn is None and not v.requires_grad and v.numel() == p.numel() for v in tensors)
        assert all(isinstance(v, torch.Tensor) or type(v) is int for v in state.values())


@pytest.mark.parametrize('k', [0, -1, 1.5, 1., True, False, None, '2', float('nan'), float('inf')])
def test_invalid_interval_rejected_before_allocation(k):
    with mock.patch('torch.zeros_like', side_effect=AssertionError('allocated before validation')):
        with pytest.raises(ValueError, match='update_interval'):
            MetaOptimize([torch.nn.Parameter(torch.ones(2))], update_interval=k)


def test_checkpoint_backward_compatibility_and_atomic_interval_validation():
    p = torch.nn.Parameter(torch.ones(2))
    opt = MetaOptimize([p], update_interval=3)
    p.grad = torch.ones_like(p)
    opt.step()
    valid = opt.state_dict()
    corruptions = [lambda s: s['hyperparameters'].update(update_interval=0),
                   lambda s: s['hyperparameters'].update(update_interval=True),
                   lambda s: s['state'][0].update(interval_steps=-1),
                   lambda s: s['state'][0].update(interval_steps=True),
                   lambda s: s['state'][0].update(interval_steps=2),
                   lambda s: s['state'][0].update(weight_start=torch.zeros(3)),
                   lambda s: s['state'][0]['weight_start'].fill_(float('nan'))]
    for corrupt in corruptions:
        bad = copy.deepcopy(valid)
        corrupt(bad)
        with pytest.raises(ValueError):
            opt.load_state_dict(bad)
        assert_tree_equal(valid, opt.state_dict())
    legacy = MetaOptimize([p]).state_dict()
    del legacy['hyperparameters']['update_interval']
    opt.load_state_dict(legacy)
    assert opt.update_interval == 1
    assert set(opt.state[p]) == {'m', 'v', 'h'}
    assert 'update_interval' not in legacy['hyperparameters']


@pytest.mark.parametrize('steps', [0, 2])
def test_sparse_rejection_does_not_advance_interval(steps):
    p, q = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    opt = MetaOptimize([p, q], update_interval=3)
    p.grad = torch.ones_like(p)
    for _ in range(steps):
        opt.step()
    q.grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.ones(1), size=q.shape)
    before, weight = opt.state_dict(), p.detach().clone()
    with pytest.raises(ValueError, match='sparse'):
        opt.step()
    assert_tree_equal(before, opt.state_dict())
    assert_tree_equal(p, weight)
