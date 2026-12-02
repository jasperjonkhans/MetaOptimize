"""CPU checks for the fixed-coordinate scalar Lion+Lion variant."""
import copy
from unittest import mock

import pytest
import torch

from meta_optimize import MetaOptimize
from meta_optimize.trace_sampling import SampledMetaLion
from test_package_optimizer import assert_tree_equal


OPTIONS = dict(alpha0=.04, meta_stepsize=.07, gamma=.93, weight_decay=.2)


def parameters():
    return [torch.nn.Parameter(torch.linspace(-.6, .7, n, dtype=torch.float64)) for n in (6, 5, 4)]


def set_gradients(opt, step):
    for i, p in enumerate(opt.params):
        grad = torch.linspace(-.8, .9, p.numel(), dtype=p.dtype).roll(step + i)
        p.grad = None if step == 4 or (step == 2 and i == 1) else grad


def test_anchored_sample_is_reproducible_without_dense_trace_allocation():
    p = torch.nn.Parameter(torch.zeros(25_348))
    with mock.patch('torch.zeros_like', wraps=torch.zeros_like) as zeros_like:
        opt = SampledMetaLion([p], seed=7)
        assert zeros_like.call_count == 1  # Only the base momentum is dense.
    q = torch.nn.Parameter(p.detach().clone())
    replay = SampledMetaLion([q], seed=7)
    state = opt.state[p]
    assert opt.r == state['h'].numel() == state['index'].numel() == 254
    assert state['index'].dtype == torch.int64
    assert state['index'].unique().numel() == opt.r
    assert torch.equal(state['index'], replay.state[q]['index'])


@pytest.mark.parametrize('r', [3, 15])
def test_projected_trace_and_weight_step_match_dense_reference_on_same_path(r):
    sampled = SampledMetaLion(parameters(), trace_size=r, seed=7, **OPTIONS)
    dense = MetaOptimize(parameters(), base='Lion', meta='Lion', **OPTIONS)
    for t in range(6):
        set_gradients(sampled, t)
        set_gradients(dense, t)
        if r < sampled.n:
            dense.meta_state[0]['beta'].copy_(sampled.meta_state[0]['beta'])
        dots = []
        for p, q in zip(sampled.params, dense.params):
            if q.grad is None:
                continue
            h, g = dense.state[q]['h'], q.grad
            if r < sampled.n:
                index = sampled.state[p]['index']
                h, g = h.take(index), g.take(index)
            dots.append(torch.dot(h, g))
        with mock.patch.object(sampled, '_meta_update', wraps=sampled._meta_update) as update:
            sampled.step()
        dense.step()
        assert update.call_count == int(bool(dots))
        if dots:
            expected = sum(dots, dots[0].new_zeros(())) * (sampled.n / r)
            assert_tree_equal(update.call_args.args[1], expected)
        for p, q in zip(sampled.params, dense.params):
            sparse, full = sampled.state[p], dense.state[q]
            assert_tree_equal(p, q)
            assert_tree_equal(sparse['m'], full['m'])
            assert_tree_equal(sparse['h'], full['h'].take(sparse['index']) if r < sampled.n else full['h'])
        assert sampled.step_count == dense.step_count
        if r == sampled.n:
            assert sampled.get_learning_rates() == dense.get_learning_rates()
            assert_tree_equal(sampled.meta_state[0]['m'], dense.meta_state[0]['m'])


def test_checkpoint_restores_indices_and_rejects_bad_indices_atomically():
    opt = SampledMetaLion(parameters(), trace_size=5, seed=7, **OPTIONS)
    for step in range(3):
        set_gradients(opt, step)
        opt.step()
    snapshot = opt.state_dict()
    replay = SampledMetaLion([torch.nn.Parameter(p.detach().clone()) for p in opt.params],
                             trace_size=5, seed=8)
    bad = copy.deepcopy(snapshot)
    populated = next(s for s in bad['state'] if s['index'].numel())
    populated['index'].fill_(1000)
    before = replay.state_dict()
    with pytest.raises(ValueError, match='index range or ordering'):
        replay.load_state_dict(bad)
    assert_tree_equal(replay.state_dict(), before)
    replay.load_state_dict(snapshot)
    assert_tree_equal(replay.state_dict(), snapshot)
    for target in (opt, replay):
        set_gradients(target, 3)
        target.step()
    assert_tree_equal(opt.params, replay.params)
    assert_tree_equal(opt.state_dict(), replay.state_dict())


@pytest.mark.parametrize('options', [dict(trace_size=0), dict(trace_size=True), dict(trace_size=16),
                                     dict(base='AdamW'), dict(meta='fixed'), dict(update_interval=2),
                                     dict(stepsize_blocks='layerwise'), dict(seed=None)])
def test_rejects_unsupported_configuration(options):
    with pytest.raises(ValueError):
        SampledMetaLion(parameters(), **options)
