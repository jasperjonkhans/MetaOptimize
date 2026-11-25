"""Fixed learning rates use native optimizer rules without Algorithm-3 traces."""
import copy
import io
from unittest import mock

import pytest
import torch

from meta_optimize import MetaOptimize
from test_package_optimizer import assert_tree_equal


@pytest.mark.parametrize('base,cls,kwargs', [
    ('SGD', torch.optim.SGD, {}),
    ('SGDm', torch.optim.SGD, {'momentum': .6}),
    ('RMSProp', torch.optim.RMSprop, {'alpha': .8, 'eps': .03}),
    ('AdamW', torch.optim.AdamW, {'betas': (.6, .8), 'eps': .03}),
])
@pytest.mark.parametrize('blocks', ['scalar', 'layerwise', [2, 1]])
def test_fixed_matches_torch_without_meta_work(base, cls, kwargs, blocks):
    ps = [torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64)) for _ in range(3)]
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    opt = MetaOptimize(ps, base=base, meta='fixed', stepsize_blocks=blocks,
                       alpha0=.1, b1=.6, b2=.8, eps=.03, weight_decay=.2)
    reference = cls(qs, lr=.1, weight_decay=.2, **kwargs)
    assert isinstance(opt.base_optimizer, cls)
    assert not opt.state  # Torch allocates only the moments actually needed, lazily.
    assert opt.meta_state == []
    count = 1 if blocks == 'scalar' else 3 if blocks == 'layerwise' else 2
    assert opt.get_learning_rates() == [.1] * count
    with mock.patch.object(opt, '_base_update', side_effect=AssertionError('manual base update')), \
         mock.patch.object(opt, '_meta_update', side_effect=AssertionError('meta update')), \
         mock.patch('torch.dot', side_effect=AssertionError('trace dot product')):
        for step in range(5):
            for i, (p, q) in enumerate(zip(ps, qs)):
                grad = None if (step + i) % 3 == 0 else torch.full_like(p, (-1.)**step * (i + 1))
                p.grad = grad
                q.grad = None if grad is None else grad.clone()
            opt.step()
            reference.step()
            for p, q in zip(ps, qs):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert all('h' not in state for state in opt.state.values())
    opt.zero_grad(set_to_none=False)
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in ps)
    opt.zero_grad()
    assert all(p.grad is None for p in ps)
    before = copy.deepcopy(opt.state_dict())
    opt.step()
    assert opt.step_count == before['step_count']


def test_fixed_lion_matches_scalar_rule_and_keeps_only_momentum():
    p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
    opt = MetaOptimize([p], base='Lion', meta='fixed', alpha0=.1, b1=.6, c1=.7, weight_decay=.2)
    w, m = p.detach().clone(), torch.zeros_like(p)
    assert not opt.state
    for grad in ([2., -1.], [-1., 3.], [0., 0.], [-3., 0.]):
        g = torch.tensor(grad, dtype=p.dtype)
        w.mul_(.98).add_((.7 * m + .3 * g).sign(), alpha=-.1)
        m.mul_(.6).add_(g, alpha=.4)
        p.grad = g
        opt.step()
        torch.testing.assert_close(p, w, rtol=1e-14, atol=1e-14)
    assert len(opt.state[p]) == 1
    assert opt.meta_state == []


@pytest.mark.parametrize('base', ['SGD', 'SGDm', 'RMSProp', 'AdamW', 'Lion'])
def test_fixed_checkpoint_roundtrip_and_no_aliasing(base):
    p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
    opt = MetaOptimize([p], base=base, meta='fixed', alpha0=.1, weight_decay=.2)
    p.grad = torch.ones_like(p)
    opt.step()
    saved = opt.state_dict()
    frozen = copy.deepcopy(saved)
    buffer = io.BytesIO()
    torch.save(saved, buffer)
    buffer.seek(0)
    q = torch.nn.Parameter(p.detach().clone())
    # Loading preserves the existing API: restore base/meta/configuration too.
    resumed = MetaOptimize([q])
    resumed.load_state_dict(torch.load(buffer, weights_only=True))
    assert resumed.meta == 'fixed' and resumed.base == base
    for _ in range(3):
        p.grad = torch.full_like(p, -.3)
        q.grad = p.grad.clone()
        opt.step()
        resumed.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert_tree_equal(opt.state_dict(), resumed.state_dict())
    assert_tree_equal(saved, frozen)


@pytest.mark.parametrize('base', ['SGD', 'SGDm', 'RMSProp', 'AdamW', 'Lion'])
def test_fixed_checkpoint_validation_and_dtype_conversion(base):
    p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    source = MetaOptimize([p], base=base, meta='fixed')
    p.grad = torch.ones_like(p)
    source.step()
    saved = source.state_dict()
    target = MetaOptimize([torch.nn.Parameter(torch.ones(2, dtype=torch.float32))])
    before = target.state_dict()
    corruptions = [lambda s: s.update(variant=source._VARIANT),
                   lambda s: s.update(meta_state=[{}]),
                   lambda s: s['state']['param_groups'][0].update(lr=.5),
                   lambda s: s['state']['state'].update({99: {}})]
    if saved['state']['state']:
        field = next(k for k in saved['state']['state'][0] if k != 'step')
        corruptions.extend([lambda s: s['state']['state'][0].update({field: torch.zeros(3)}),
                            lambda s: s['state']['state'][0][field].fill_(float('nan')),
                            lambda s: s['state']['state'][0][field].fill_(1e100)])
    for corrupt in corruptions:
        bad = copy.deepcopy(saved)
        corrupt(bad)
        with pytest.raises(ValueError):
            target.load_state_dict(bad)
        assert_tree_equal(target.state_dict(), before)
    target.load_state_dict(saved)
    for state in target.state.values():
        assert all(v.dtype == torch.float32 for k, v in state.items() if k != 'step')
    assert_tree_equal(source.state_dict(), saved)


@pytest.mark.parametrize('k', [1, 3])
def test_adaptive_checkpoint_can_replace_fixed_wrapper(k):
    source = MetaOptimize([torch.nn.Parameter(torch.ones(2))], meta_stepsize=0., update_interval=k)
    target = MetaOptimize([torch.nn.Parameter(torch.ones(2))], meta='fixed')
    assert source.base_optimizer is None  # Zero meta step size is NOT meta="fixed".
    target.load_state_dict(source.state_dict())
    assert target.base_optimizer is None
    assert target.meta == 'Lion'
    assert_tree_equal(target.state_dict(), source.state_dict())


def test_fixed_sparse_gradients_rejected_before_any_update():
    p, q = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    opt = MetaOptimize([p, q], base='AdamW', meta='fixed', weight_decay=.2)
    p.grad = torch.ones_like(p)
    q.grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.]), size=(2,))
    with pytest.raises(ValueError, match='sparse'):
        opt.step()
    torch.testing.assert_close(p, torch.ones_like(p))
    assert not opt.state
    assert opt.step_count == 0
