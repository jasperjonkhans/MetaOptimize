"""Indirect loss-hyperparameter sensitivities, timing and checkpoint regressions."""
import copy
import io
import math

import pytest
import torch

from meta_optimize import MetaOptimize
from test_package_optimizer import assert_tree_equal

BASES = ('SGD', 'SGDm', 'RMSProp', 'AdamW')
METAS = ('Lion', 'Adam', 'RMSProp', 'fixed')


def parameter(dtype=torch.float64):
    return torch.nn.Parameter(torch.tensor([1., -2.], dtype=dtype))


def gradient(epsilon, t, p):
    return p.new_tensor([1., -0.5]) * epsilon.exp() + p.new_tensor([-2., 3.]) * epsilon.square() + t * .1


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('gamma', [1., .7])
@pytest.mark.parametrize('k', [1, 3])
def test_hf_sensitivities_match_discounted_finite_differences_for_linear_loss(base, gamma, k):
    # No weight Hessian or meta feedback: the HF sensitivity is exact for this loss.
    options = dict(base=base, meta='Lion', alpha0=.1, meta_stepsize=0.,
                   gamma=gamma, b1=.6, b2=.8, weight_decay=.2, eps=.03, update_interval=k)
    p = parameter()
    optimizer = MetaOptimize([p], epsilon0=.2, epsilon_lr=0., **options)
    states = []
    for t in range(1, 5):
        optimizer.step(loss=(p * gradient(optimizer.epsilon, t, p)).sum())
        states.append((p.detach().clone(), copy.deepcopy(optimizer.state[p])))

    def reference(shift_step, perturbation):
        w = parameter()
        opt = MetaOptimize([w], **options)
        result = []
        for t in range(1, 5):
            epsilon = w.new_tensor(.2 * math.exp(perturbation if t == shift_step else 0.))
            w.grad = gradient(epsilon, t, w)
            opt.step()
            result.append({'h': w.detach().clone(), 'm': opt.state[w]['m'].clone(),
                           'v': opt.state[w]['v'].clone()})
        return result

    delta = 1e-5
    expected = [{key: torch.zeros_like(p) for key in ('h', 'm', 'v')} for _ in states]
    for s in range(1, 5):
        plus, minus = reference(s, delta), reference(s, -delta)
        for t in range(s, 5):
            for key in expected[t - 1]:
                expected[t - 1][key] += gamma ** (t - s) * (plus[t - 1][key] - minus[t - 1][key]) / (2 * delta)
    for (_, state), oracle in zip(states, expected):
        for key, value in oracle.items():
            torch.testing.assert_close(state['eps_' + key], value, rtol=2e-7, atol=2e-9)


@pytest.mark.parametrize('second_sign', [1., -1.])
def test_epsilon_uses_old_indirect_trace_and_can_increase_or_decrease(second_sign):
    p = parameter()
    optimizer = MetaOptimize([p], base='SGD', meta='Lion', alpha0=.1,
                             epsilon0=.2, epsilon_lr=.07, meta_stepsize=.02)
    initial_epsilon = optimizer.epsilon
    first = optimizer.step(loss=(p * initial_epsilon).sum())
    assert first.keys() == {'eps'}
    assert first['eps'] is optimizer.epsilon and first['eps'] is not initial_epsilon
    assert first['eps'].item() == pytest.approx(.2)
    assert first['eps'].is_leaf and first['eps'].requires_grad
    torch.testing.assert_close(p, p.new_tensor([.98, -2.02]))
    result = optimizer.step(loss=(second_sign * p * first['eps']).sum())
    assert result['eps'].item() == pytest.approx(.2 * math.exp(.07 * second_sign))
    assert result['eps'].grad_fn is None


@pytest.mark.parametrize('meta,direction', [
    ('RMSProp', -2 / (math.sqrt(12) + 1)), ('Adam', 2 / 5), ('Lion', 1.),
])
def test_epsilon_reuses_meta_rule_with_its_own_learning_rate(meta, direction):
    p = torch.nn.Parameter(torch.tensor(3., dtype=torch.float64))
    optimizer = MetaOptimize([p], base='SGD', meta=meta, alpha0=.1,
                             epsilon0=.2, epsilon_lr=.3, meta_stepsize=.02,
                             meta_b1=.5, meta_b2=.5, meta_c1=.75, eps=1.)
    optimizer.state[p]['eps_h'].fill_(.5)
    optimizer.epsilon_state['m'].fill_(1.)
    optimizer.epsilon_state['v'].fill_(8.)
    result = optimizer.step(loss=-4 * p + 0 * optimizer.epsilon)
    assert result['eps'].item() == pytest.approx(.2 * math.exp(-.3 * direction))
    assert p.item() == pytest.approx(3.4)
    assert optimizer.epsilon_lr != optimizer.meta_stepsize


def test_default_rate_no_direct_epsilon_descent_and_interval_timing():
    p = parameter()
    optimizer = MetaOptimize([p], base='SGD', epsilon0=.2, meta_stepsize=.04, update_interval=3)
    assert optimizer.epsilon_lr == .04
    for _ in range(5):
        optimizer.step(loss=optimizer.epsilon.square() + 0 * p.sum())
        assert optimizer.epsilon.item() == pytest.approx(.2)
    assert optimizer.step_count == 5
    for t in range(6, 10):
        optimizer.step(loss=(p * optimizer.epsilon).sum())
        if t < 9:
            assert optimizer.epsilon.item() == pytest.approx(.2)
    assert optimizer.epsilon.item() == pytest.approx(.2 * math.exp(.04))


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', METAS)
def test_resume_roundtrip_and_no_persistent_graph(base, meta):
    p = parameter()
    optimizer = MetaOptimize([p], base=base, meta=meta, epsilon0=.2, epsilon_lr=.03,
                             meta_stepsize=.01, update_interval=3)

    def advance(opt, t):
        opt.zero_grad()
        opt.step(loss=(opt.params[0] * gradient(opt.epsilon, t, opt.params[0])).sum())

    for t in range(1, 6):
        advance(optimizer, t)
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    frozen = copy.deepcopy(saved)
    q = torch.nn.Parameter(p.detach().clone())
    resumed = MetaOptimize([q], meta='fixed' if meta != 'fixed' else 'Lion')
    resumed.load_state_dict(saved)
    assert_tree_equal(saved, resumed.state_dict())
    assert resumed.epsilon.is_leaf and resumed.epsilon.requires_grad
    for t in range(6, 11):
        advance(optimizer, t)
        advance(resumed, t)
        assert_tree_equal(p, q)
        assert_tree_equal(optimizer.state_dict(), resumed.state_dict())
        for state in [*optimizer.state.values(), optimizer.epsilon_state]:
            assert all(not value.requires_grad and value.grad_fn is None
                       for value in state.values() if isinstance(value, torch.Tensor))
    assert_tree_equal(saved, frozen)
    if meta == 'fixed':
        assert optimizer.epsilon.item() == pytest.approx(.2)


@pytest.mark.parametrize('base', BASES)
@pytest.mark.parametrize('meta', ['Lion', 'Adam', 'RMSProp'])
def test_zero_epsilon_rate_preserves_weights_and_learning_rate_adaptation(base, meta):
    p, q = parameter(), parameter()
    adaptive = MetaOptimize([p], base=base, meta=meta, epsilon0=.2, epsilon_lr=0.)
    reference = MetaOptimize([q], base=base, meta=meta)
    for _ in range(5):
        adaptive.zero_grad()
        reference.zero_grad()
        adaptive.step(loss=(p.square() * adaptive.epsilon).sum())
        (q.square() * p.new_tensor(.2).log().exp()).sum().backward()
        reference.step()
        assert_tree_equal(p, q)
        assert_tree_equal(adaptive.meta_state, reference.meta_state)


def test_global_epsilon_trace_respects_each_learning_rate_block():
    p, q = parameter(), parameter()
    optimizer = MetaOptimize([p, q], base='SGD', stepsize_blocks='layerwise', epsilon0=.2)
    optimizer.meta_state[0]['beta'].fill_(math.log(.1))
    optimizer.meta_state[1]['beta'].fill_(math.log(.3))
    optimizer.step(loss=(p * optimizer.epsilon + q * optimizer.epsilon.square()).sum())
    torch.testing.assert_close(optimizer.state[p]['eps_h'], p.new_full(p.shape, -.02))
    torch.testing.assert_close(optimizer.state[q]['eps_h'], q.new_full(q.shape, -.024))


@pytest.mark.parametrize('source_meta', ['fixed', 'Lion'])
@pytest.mark.parametrize('target_meta', ['fixed', 'Lion'])
def test_checkpoint_enables_and_disables_epsilon(source_meta, target_meta):
    for source_enabled in (False, True):
        source = MetaOptimize([parameter()], meta=source_meta,
                              epsilon0=.2 if source_enabled else None)
        target = MetaOptimize([parameter(torch.float32)], meta=target_meta,
                              epsilon0=None if source_enabled else .2)
        target.load_state_dict(source.state_dict())
        assert (target.epsilon is not None) == source_enabled
        if source_enabled:
            assert target.epsilon.dtype == torch.float32
        else:
            assert target.epsilon_state is None
            if target.meta != 'fixed':
                assert set(target.state[target.params[0]]) == {'m', 'v', 'h'}


def test_missing_gradients_freeze_sensitivity_and_empty_step_returns_dict():
    p, q = parameter(), parameter()
    optimizer = MetaOptimize([p, q], base='SGD', epsilon0=.2, update_interval=2)
    optimizer.step(loss=((p + q) * optimizer.epsilon).sum())
    keys = ('eps_h', 'eps_m', 'eps_v', 'm', 'v')
    before = {key: optimizer.state[q][key].clone() for key in keys}
    optimizer.step(loss=(p * optimizer.epsilon).sum())
    assert q.grad is None
    assert_tree_equal(before, {key: optimizer.state[q][key] for key in keys})
    before = optimizer.state_dict()
    result = optimizer.step(loss=optimizer.epsilon.square())
    assert result['eps'] is optimizer.epsilon
    assert_tree_equal(before, optimizer.state_dict())
    plain = MetaOptimize([parameter()])
    assert plain.step() == {'eps': None}
    plain.params[0].sum().backward()
    assert plain.step() == {'eps': None}


@pytest.mark.parametrize('kwargs', [
    *[{'epsilon0': value} for value in (0., -.2, True, float('nan'), float('inf'))],
    *[{'epsilon_lr': value} for value in (-.1, True, float('nan'), float('inf'))],
    {'epsilon0': .2, 'base': 'Lion'},
])
def test_invalid_epsilon_configuration(kwargs):
    with pytest.raises(ValueError):
        MetaOptimize([parameter()], **kwargs)


def test_invalid_epsilon_loss_fails_before_state_changes():
    p = parameter()
    optimizer = MetaOptimize([p], epsilon0=.2)
    for loss in (None, 3., p, p.sum().detach(), p.sum()):
        before, weights = optimizer.state_dict(), p.detach().clone()
        with pytest.raises(ValueError):
            optimizer.step(loss=loss)
        assert_tree_equal(before, optimizer.state_dict())
        assert_tree_equal(p, weights)
    with pytest.raises(ValueError, match='require gradients'):
        MetaOptimize([torch.ones(2)], epsilon0=.2)
    with pytest.raises(ValueError, match='representable'):
        MetaOptimize([parameter(torch.float32)], epsilon0=1e-300)
    with pytest.raises(ValueError, match='epsilon0'):
        MetaOptimize([parameter()]).step(loss=p.sum())


def test_epsilon_checkpoint_validation_is_atomic_and_legacy_loads():
    optimizer = MetaOptimize([parameter()], epsilon0=.2, update_interval=3)
    optimizer.step(loss=(optimizer.params[0] * optimizer.epsilon).sum())
    valid = optimizer.state_dict()
    corruptions = [lambda s: s.pop('epsilon_state'),
                   lambda s: s.update(epsilon_state=None),
                   lambda s: s['epsilon_state'].update(beta=torch.zeros(2)),
                   lambda s: s['epsilon_state']['beta'].fill_(1e4),
                   lambda s: s['epsilon_state']['v'].fill_(-1),
                   lambda s: s['state'][0]['eps_h'].fill_(float('nan')),
                   lambda s: s['state'][0].pop('eps_m'),
                   lambda s: s['hyperparameters'].update(epsilon_lr=-.1)]
    for corrupt in corruptions:
        saved = copy.deepcopy(valid)
        corrupt(saved)
        frozen = copy.deepcopy(saved)
        with pytest.raises(ValueError):
            optimizer.load_state_dict(saved)
        assert_tree_equal(valid, optimizer.state_dict())
        assert_tree_equal(saved, frozen)
    legacy = MetaOptimize([parameter()]).state_dict()
    legacy.pop('epsilon_state')
    legacy['hyperparameters'].pop('epsilon0')
    legacy['hyperparameters'].pop('epsilon_lr')
    optimizer.load_state_dict(legacy)
    assert optimizer.epsilon is None and optimizer.epsilon_state is None
    assert optimizer.epsilon_lr == optimizer.meta_stepsize
