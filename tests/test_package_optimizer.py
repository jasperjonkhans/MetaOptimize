"""Algorithm-3 equations and manual API regressions, offline with real Torch."""
import copy
import io
import math
import subprocess
import sys
from unittest import mock

import pytest
import torch

from meta_optimize import MetaOptimize

BASES = ('SGD', 'SGDm', 'RMSProp', 'AdamW', 'Lion')
ADAPTIVE_METAS = ('RMSProp', 'Adam', 'Lion')
METAS = (*ADAPTIVE_METAS, 'fixed')


def parameters(count=1, dtype=torch.float64):
    return [torch.nn.Parameter(torch.tensor([1., -2.], dtype=dtype)) for _ in range(count)]


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype
        assert left.device == right.device
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for x, y in zip(left, right):
            assert_tree_equal(x, y)
    else:
        assert left == right


@pytest.mark.parametrize('base,direction', [
    ('SGD', -4.), ('SGDm', 2.), ('Lion', 1.),
    # RMS: v_new=.5*8+.5*16=12; v_hat=24.
    ('RMSProp', -4 / (math.sqrt(24) + 1)),
    # Adam: OLD m_hat=2/.5=4, OLD v_hat=8/.5=16 (new m=-1,v=12 ignored).
    ('AdamW', 4 / 5),
])
def test_hand_base_weight_and_trace(base, direction):
    p = torch.nn.Parameter(torch.tensor(3., dtype=torch.float64))
    opt = MetaOptimize([p], base=base, meta='Lion', meta_stepsize=0., alpha0=.1, b1=.5, b2=.5,
                       c1=.75, gamma=.8, weight_decay=.2, eps=1)
    opt.state[p]['m'].fill_(2)
    opt.state[p]['v'].fill_(8)
    opt.state[p]['h'].fill_(.25)
    p.grad = torch.tensor(-4., dtype=p.dtype)
    opt.step()
    delta = -.1 * (direction + .2 * 3)
    assert p.item() == pytest.approx(3 + delta, abs=1e-14)
    assert opt.state[p]['h'].item() == pytest.approx(.8 * .98 * .25 + delta, abs=1e-14)
    if base in ('SGDm', 'Lion', 'AdamW'):
        assert opt.state[p]['m'].item() == -1
    if base in ('RMSProp', 'AdamW'):
        assert opt.state[p]['v'].item() == 12
    assert opt.get_learning_rates() == pytest.approx([.1])


@pytest.mark.parametrize('meta,direction,m,v', [
    # z=h_old*g=-2. The NEW trace would give a different signal.
    ('RMSProp', -2 / (math.sqrt(12) + 1), 1., 6.),
    ('Adam', 2 / 5, -.5, 6.),  # old m_hat=2, old v_hat=16, not the new negative m
    ('Lion', 1., -.5, 8.),  # .75*1+.25*(-2)=+.25; new moment would reverse the sign
])
def test_hand_meta_uses_old_trace_old_moment_and_old_alpha(meta, direction, m, v):
    p = torch.nn.Parameter(torch.tensor(3., dtype=torch.float64))
    opt = MetaOptimize([p], base='SGD', meta=meta, alpha0=.1, meta_stepsize=.2,
                       meta_b1=.5, meta_b2=.5, meta_c1=.75, eps=1)
    opt.state[p]['h'].fill_(.5)
    opt.meta_state[0]['m'].fill_(1)
    opt.meta_state[0]['v'].fill_(8)
    p.grad = torch.tensor(-4., dtype=p.dtype)
    opt.step()
    assert p.item() == pytest.approx(3.4)  # old alpha=.1, irrespective of meta update
    assert opt.meta_state[0]['beta'].item() == pytest.approx(math.log(.1) - .2 * direction)
    assert opt.meta_state[0]['m'].item() == pytest.approx(m)
    assert opt.meta_state[0]['v'].item() == pytest.approx(v)


def scalar_rule(alg, g, m, v, t, rho, lam, c, eps):
    """Independent scalar arithmetic oracle, including printed t vs old moments."""
    new_m = rho * m + (1 - rho) * g if alg in ('SGDm', 'Lion', 'Adam', 'AdamW') else m
    new_v = lam * v + (1 - lam) * g * g if alg in ('RMSProp', 'Adam', 'AdamW') else v
    if alg in ('Adam', 'AdamW'):
        d = (m / (1 - rho**t)) / (math.sqrt(v / (1 - lam**t)) + eps)
    elif alg == 'RMSProp':
        d = g / (math.sqrt(new_v / (1 - lam**t)) + eps)
    elif alg == 'Lion':
        d = c * m + (1 - c) * g
        d = (d > 0) - (d < 0)
    elif alg == 'SGDm':
        d = m
    else:
        d = g
    return d, new_m, new_v


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', ADAPTIVE_METAS)
def test_adaptive_pairs_multistep_scalar_oracle(base, meta):
    p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
    opt = MetaOptimize([p], base=base, meta=meta, alpha0=.1, meta_stepsize=.07,
                       gamma=.8, b1=.5, b2=.25, c1=.7, meta_b1=.6,
                       meta_b2=.4, meta_c1=.7, weight_decay=.2, eps=.01)
    w, h, m, v = [1., -2.], [0., 0.], [0., 0.], [0., 0.]
    beta, M, V = math.log(.1), 0., 0.
    for t, grads in enumerate(([2., -1.], [-1., 3.], [.5, -2.], [-3., 0.]), 1):
        a, z = math.exp(beta), sum(x * g for x, g in zip(h, grads))
        for i, g in enumerate(grads):
            direction, m[i], v[i] = scalar_rule(base, g, m[i], v[i], t, .5, .25, .7, .01)
            delta = -a * (direction + .2 * w[i])
            w[i] += delta
            h[i] = .8 * (1 - .2 * a) * h[i] + delta
        direction, M, V = scalar_rule(meta, z, M, V, t, .6, .4, .7, .01)
        beta -= .07 * direction
        p.grad = torch.tensor(grads, dtype=p.dtype)
        opt.step()
        torch.testing.assert_close(p, torch.tensor(w, dtype=p.dtype), rtol=1e-13, atol=1e-14)
        for key, expected in (('h', h), ('m', m), ('v', v)):
            torch.testing.assert_close(opt.state[p][key], torch.tensor(expected, dtype=p.dtype), rtol=1e-13, atol=1e-14)
        for key, expected in (('beta', beta), ('m', M), ('v', V)):
            assert opt.meta_state[0][key].item() == pytest.approx(expected, abs=1e-13)


def test_printed_adam_startup_clock_and_decay():
    p = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    opt = MetaOptimize([p], alpha0=.1, b1=.5, b2=.5, weight_decay=.2, meta='Adam')
    p.grad = torch.tensor(2., dtype=p.dtype)
    opt.step()
    assert p.item() == pytest.approx(.98)  # old zero moments: decay only
    assert opt.state[p]['h'].item() == pytest.approx(-.02)
    opt.step()
    d = (1 / .75) / (math.sqrt(2 / .75) + opt.eps)
    assert p.item() == pytest.approx(.98 * .98 - .1 * d)
    assert opt.meta_state[0]['beta'].item() == pytest.approx(math.log(.1))  # old M=0
    assert opt.step_count == 2


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', METAS)
@pytest.mark.parametrize('blocks', ['scalar', 'layerwise', [2, 1]])
def test_pair_training_and_checkpoint_roundtrip(base, meta, blocks):
    ps = parameters(3)
    opt = MetaOptimize(ps, base=base, meta=meta, stepsize_blocks=blocks, weight_decay=.1)
    for _ in range(4):
        opt.zero_grad()
        sum(p.square().sum() for p in ps).backward()
        opt.step()
    snapshot = opt.state_dict()
    buffer = io.BytesIO()
    torch.save(snapshot, buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    resumed = MetaOptimize(qs, stepsize_blocks=blocks, alpha0=.9)
    resumed.load_state_dict(saved)
    assert_tree_equal(snapshot, resumed.state_dict())
    frozen = copy.deepcopy(saved)
    for _ in range(3):
        for optimizer in (opt, resumed):
            optimizer.zero_grad()
            sum(p.square().sum() for p in optimizer.params).backward()
            optimizer.step()
    for p, q in zip(ps, qs):
        assert_tree_equal(p, q)
        assert torch.isfinite(p).all()
    assert_tree_equal(opt.state_dict(), resumed.state_dict())
    assert_tree_equal(saved, frozen)
    assert_tree_equal(snapshot, frozen)


def test_fixed_blocks_missing_members_and_global_clock():
    ps = parameters(9)
    opt = MetaOptimize(ps, base='SGD', meta='Lion', stepsize_blocks=[3, 3, 3], meta_stepsize=.1)
    for block, a in zip(opt.meta_state, [.1, .01, .001]):
        block['beta'].fill_(math.log(a))
    for i, p in enumerate(ps):
        opt.state[p]['h'].fill_(1)
        p.grad = None if i in (0, 4, 8) else torch.ones_like(p)
    before = opt.state_dict()
    opt.step()
    for i, p in enumerate(ps):
        a = 0 if i in (0, 4, 8) else [.1, .01, .001][i // 3]
        torch.testing.assert_close(p, torch.tensor([1-a, -2-a], dtype=p.dtype))
    for old, new in zip(before['meta_state'], opt.meta_state):
        assert new['beta'].item() == pytest.approx(old['beta'].item() - .1)
    assert opt.step_count == 1
    opt.zero_grad()
    before = opt.state_dict()
    opt.step()
    assert_tree_equal(before, opt.state_dict())


def test_adam_bias_clock_is_global_even_after_missing_gradients():
    p, q = [torch.nn.Parameter(torch.tensor(1., dtype=torch.float64)) for _ in range(2)]
    opt = MetaOptimize([p, q], base='AdamW', meta='Adam', stepsize_blocks='layerwise',
                       alpha0=.1, b1=.5, b2=.5, meta_b1=.5, meta_b2=.5, gamma=1)
    opt.state[q]['h'].fill_(.5)
    p.grad = torch.tensor(2., dtype=p.dtype)
    opt.step()  # t=1: q and its block are completely frozen
    p.grad = None
    q.grad = torch.tensor(2., dtype=q.dtype)
    opt.step()  # t=2: q's first active step, old moments zero
    assert q.item() == 1
    assert opt.meta_state[1]['m'].item() == .5  # z=.5*2=1
    q.grad.fill_(1)
    opt.step()  # t=3, not q's local t=2: denominator 1-.5**3=.875
    direction = (1 / .875) / (math.sqrt(2 / .875) + opt.eps)
    assert q.item() == pytest.approx(1 - .1 * direction)
    meta_direction = (.5 / .875) / (math.sqrt(.5 / .875) + opt.eps)
    assert opt.meta_state[1]['beta'].item() == pytest.approx(math.log(.1) - .001 * meta_direction)
    assert opt.step_count == 3


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', ADAPTIVE_METAS)
def test_inactive_blocks_freeze_but_zero_gradients_are_active(base, meta):
    ps = parameters(3)
    opt = MetaOptimize(ps, base=base, meta=meta, stepsize_blocks='layerwise', weight_decay=.5)
    for p in ps:
        opt.state[p]['m'].fill_(1)
        opt.state[p]['h'].fill_(1)
    for block in opt.meta_state:
        block['m'].fill_(1)
    before = opt.state_dict()
    ps[1].grad = torch.zeros_like(ps[1])
    opt.step()
    after = opt.state_dict()
    for i in (0, 2):
        assert_tree_equal(before['state'][i], after['state'][i])
        assert_tree_equal(before['meta_state'][i], after['meta_state'][i])
        assert_tree_equal(ps[i], torch.tensor([1., -2.], dtype=ps[i].dtype))
    assert not torch.equal(ps[1], ps[0])
    assert opt.step_count == 1


@pytest.mark.parametrize('kwargs', [dict(approximation=x) for x in ('full', 'L', '1x1', None, False)] +
                         [dict(hessian_free=x) for x in (False, None, 1)])
def test_unsupported_modes_before_any_changes(kwargs):
    def never_consume():
        raise AssertionError('consumed parameters before mode check')
        yield
    with pytest.raises(NotImplementedError):
        MetaOptimize(never_consume(), **kwargs)
    ps = parameters()
    opt = MetaOptimize(ps)
    ps[0].grad = torch.ones_like(ps[0])
    saved = opt.state_dict()
    weights, grad = ps[0].detach().clone(), ps[0].grad.clone()
    broken = copy.deepcopy(saved)
    broken['hyperparameters'].update(kwargs)
    with pytest.raises(NotImplementedError):
        opt.load_state_dict(broken)
    assert_tree_equal(saved, opt.state_dict())
    for key, value in kwargs.items():
        setattr(opt, key, value)
    before = opt.state_dict()
    for action in (opt.step, opt.zero_grad, lambda: opt.load_state_dict(saved)):
        with pytest.raises(NotImplementedError):
            action()
        assert_tree_equal(before, opt.state_dict())
        assert_tree_equal(weights, ps[0])
        assert_tree_equal(grad, ps[0].grad)


@pytest.mark.parametrize('kwargs', [dict(base='Adam'), dict(meta='SGD')] +
                         [dict(stepsize_blocks=b) for b in ([1], [0, 2], [-1, 3], [.5, 1.5], [], [True, 1], 'bad', None)] +
                         [{name: x} for name in ('alpha0', 'eps') for x in (0, -.1, float('nan'), float('inf'))] +
                         [{name: x} for name in ('b1', 'b2', 'c1', 'meta_b1', 'meta_b2', 'meta_c1') for x in (-.1, 1, True)] +
                         [{name: x} for name in ('gamma', 'meta_stepsize', 'weight_decay') for x in (-.1, float('nan'), float('inf'))] +
                         [dict(gamma=1.1)])
def test_invalid_constructor_before_state_allocation(kwargs):
    with mock.patch('torch.zeros_like', side_effect=AssertionError('allocated before validation')):
        with pytest.raises(ValueError):
            MetaOptimize(parameters(2), **kwargs)


def test_invalid_parameters_and_sparse_atomicity():
    ps = parameters(2)
    for invalid in ([], [ps[0], ps[0]], [torch.tensor([1])], [object()],
                    [ps[0], torch.ones(2, dtype=torch.float32)]):
        with pytest.raises(ValueError):
            MetaOptimize(invalid)
    opt = MetaOptimize(ps, weight_decay=.1)
    ps[0].grad = torch.ones_like(ps[0])
    ps[1].grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.], dtype=ps[1].dtype), size=ps[1].shape)
    before = opt.state_dict()
    with pytest.raises(ValueError, match='sparse'):
        opt.step()
    assert_tree_equal(before, opt.state_dict())
    for p in ps:
        assert_tree_equal(p, torch.tensor([1., -2.], dtype=p.dtype))


def test_checkpoint_validation_dtype_conversion_and_no_aliasing():
    opt = MetaOptimize(parameters(2), stepsize_blocks='layerwise')
    valid = opt.state_dict()
    corruptions = [lambda s: s.update(version=2), lambda s: s.update(variant='package_adamw_lion_hg_v1'),
                   lambda s: s.update(step_count=-1), lambda s: s.update(step_count=True),
                   lambda s: s.update(block_sizes=[2]), lambda s: s.update(param_shapes=[(3,), (2,)]),
                   lambda s: s['hyperparameters'].update(b1=1), lambda s: s['state'].pop(),
                   lambda s: s['state'][0].update(h=torch.zeros(3)),
                   lambda s: s['state'][0]['v'].fill_(-1),
                   lambda s: s['meta_state'][0]['beta'].fill_(10000),
                   lambda s: s['meta_state'][0].update(m='bad')]
    for field in ('m', 'v', 'h'):
        corruptions.append(lambda s, f=field: s['state'][0][f].fill_(float('nan')))
    for field in ('m', 'v', 'beta'):
        corruptions.append(lambda s, f=field: s['meta_state'][0][f].fill_(float('inf')))
    for corrupt in corruptions:
        bad = copy.deepcopy(valid)
        corrupt(bad)
        frozen = copy.deepcopy(bad)
        with pytest.raises(ValueError):
            opt.load_state_dict(bad)
        assert_tree_equal(valid, opt.state_dict())
        assert_tree_equal(frozen, bad)
    target = MetaOptimize(parameters(2, dtype=torch.float32), stepsize_blocks='layerwise')
    target.load_state_dict(valid)
    assert target.meta_state[0]['beta'].dtype == torch.float32
    assert target.state[target.params[0]]['h'].dtype == torch.float32
    valid['state'][0]['h'].fill_(1e100)
    before = target.state_dict()
    with pytest.raises(ValueError, match='destination dtype'):
        target.load_state_dict(valid)
    assert_tree_equal(before, target.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_checkpoint_moves_to_cuda():
    source = MetaOptimize(parameters())
    target = MetaOptimize([torch.nn.Parameter(source.params[0].detach().cuda())])
    target.load_state_dict(source.state_dict())
    assert target.state[target.params[0]]['h'].is_cuda
    assert target.meta_state[0]['beta'].is_cuda


def test_manual_protocol_and_public_exports():
    p, missing = parameters(2)
    opt = MetaOptimize([p, missing])
    assert opt.approximation == '2x2' and opt.hessian_free is True
    p.square().sum().backward()
    grad = p.grad.clone()
    opt.step()
    assert_tree_equal(p.grad, grad)
    opt.zero_grad(set_to_none=False)
    assert torch.count_nonzero(p.grad) == 0
    assert missing.grad is None
    opt.zero_grad()
    assert p.grad is None
    assert not isinstance(opt, torch.optim.Optimizer)
    code = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torchvision', 'jax', 'optax', 'chex', 'tensorflow', 'haiku'}:
        raise AssertionError('optional import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import meta_optimize
assert meta_optimize.__all__ == ['MetaOptimize', 'ActivationMetaOptimize']
assert not hasattr(meta_optimize, 'MetaOptimize_AdamW_Lion_hg')
from meta_optimize import ActivationMetaOptimize, MetaOptimize
'''
    subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True)
