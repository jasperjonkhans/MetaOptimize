"""Fixed-coordinate sensitivity traces for scalar, Hessian-free Lion+Lion."""
import math
import random

import torch

from .optimizer import MetaOptimize


def _uniform_ids(n, r, seed):
    """Floyd's uniform subset algorithm, without a length-n mask or permutation."""
    rng, selected = random.Random(seed), set()
    for j in range(n - r, n):
        i = rng.randrange(j + 1)
        selected.add(j if i in selected else i)
    return sorted(selected)


def _validate_lion(config):
    if (config.get('base', 'Lion'), config.get('meta', 'Lion'), config.get('stepsize_blocks', 'scalar'),
            config.get('update_interval', 1)) != ('Lion', 'Lion', 'scalar', 1):
        raise ValueError('trace sampling requires scalar Lion+Lion with update_interval=1')


class SampledMetaLion(MetaOptimize):
    """Draw one fixed sample per run; all weights and Lion momentum stay dense.

    Omitting trace_size uses the experimental anchored square-root budget.
    trace_size=n takes the native dense update path without unused second moments.
    """

    # Keep snapshots compatible with the original sampling experiments.
    _VARIANT = 'hf_a_scalar_lion_fixed_projection_v1'

    def __init__(self, params, *, trace_size=None, seed=0, **config):
        _validate_lion(config)
        if type(seed) is not int:
            raise ValueError('seed must be an integer')
        # Reuse base validation without allocating adaptive dense traces.
        super().__init__(params, **dict(config, base='Lion', meta='fixed'))
        self.meta = 'Lion'
        self.base_optimizer = None
        self.n = sum(p.numel() for p in self.params)
        self.r = min(self.n, math.ceil(254 * math.sqrt(self.n / 25_348))) if trace_size is None else trace_size
        if type(self.r) is not int or not 1 <= self.r <= self.n:
            raise ValueError('trace_size must be an integer in [1, n]')
        if self.r == self.n:
            self.state = {p: dict(m=torch.zeros_like(p), h=torch.zeros_like(p)) for p in self.params}
        else:
            ids = _uniform_ids(self.n, self.r, seed)
            self.state = {}
            start = cursor = 0
            for p in self.params:
                end = start + p.numel()
                first = cursor
                while cursor < self.r and ids[cursor] < end:
                    cursor += 1
                index = torch.tensor([i - start for i in ids[first:cursor]], device=p.device, dtype=torch.int64)
                self.state[p] = dict(m=torch.zeros_like(p), h=p.new_zeros(index.shape), index=index)
                start = end
        p = self.params[0]
        self.meta_state = [dict(beta=p.new_tensor(math.log(self.alpha0)), m=p.new_zeros(()))]

    def _projected_dot(self, p):
        state = self.state[p]
        if not state['index'].numel():
            return state['h'].new_zeros(())
        return torch.dot(state['h'], p.grad.take(state['index']))

    def _projected_base_update(self, p, grad, state, alpha):
        # Match the dense Lion operation order; project its actual delta, including decay.
        moment = state['m']
        delta = (self.c1 * moment + (1 - self.c1) * grad).sign().mul(-alpha)
        if self.weight_decay:
            delta.addcmul_(p, alpha, value=-self.weight_decay)
        moment.mul_(self.b1).add_(grad, alpha=1 - self.b1)
        p.add_(delta)
        if state['index'].numel():
            state['h'].mul_(self.gamma * (1 - self.weight_decay * alpha)).add_(delta.take(state['index']))

    @torch.no_grad()
    def step(self):
        if self.r == self.n:
            return super().step()
        self._validate_modes(self.approximation, self.hessian_free)
        active = [p for p in self.params if p.grad is not None]
        if any(p.grad.layout != torch.strided for p in active):
            raise ValueError('sparse gradients are not supported')
        if not active:
            return
        self.step_count += 1
        meta = self.meta_state[0]
        alpha = meta['beta'].exp()
        z = sum((self._projected_dot(p) for p in active), meta['beta'].new_zeros(())) * (self.n / self.r)
        for p in active:
            self._projected_base_update(p, p.grad, self.state[p], alpha)
        self._meta_update(meta, z)

    @torch.no_grad()
    def load_state_dict(self, checkpoint):
        """Restore the sampled indices and optimizer state after validating the whole snapshot."""
        def fail(message):
            raise ValueError(f'invalid sampled Lion checkpoint: {message}')

        if (not isinstance(checkpoint, dict) or set(checkpoint) != {
                'version', 'variant', 'step_count', 'param_shapes', 'block_sizes',
                'hyperparameters', 'state', 'meta_state'} or
                type(checkpoint['version']) is not int or checkpoint['version'] != 1 or
                checkpoint['variant'] != self._VARIANT):
            fail('schema or variant')
        cfg = checkpoint['hyperparameters']
        if not isinstance(cfg, dict) or set(cfg) != set(self._CONFIG_KEYS):
            fail('hyperparameters')
        _validate_lion(cfg)
        self._validate_config(cfg)
        step = checkpoint['step_count']
        if (type(step) is not int or step < 0 or
                checkpoint['param_shapes'] != [tuple(p.shape) for p in self.params] or
                checkpoint['block_sizes'] != list(self._block_sizes)):
            fail('step count or layout')

        def load_float(t, p, shape):
            if (not isinstance(t, torch.Tensor) or t.layout != torch.strided or
                    not t.is_floating_point() or t.shape != shape):
                fail('state tensor shape, layout or dtype')
            t = t.detach().to(p, copy=True)
            if not torch.isfinite(t).all().item():
                fail('non-finite state')
            return t

        saved, meta = checkpoint['state'], checkpoint['meta_state']
        if (not isinstance(saved, list) or len(saved) != len(self.params) or
                not isinstance(meta, list) or len(meta) != 1 or
                not isinstance(meta[0], dict) or set(meta[0]) != {'beta', 'm'}):
            fail('state count or scalar state')
        result, count = {}, 0
        for p, entry in zip(self.params, saved):
            if not isinstance(entry, dict) or set(entry) != set(self.state[p]):
                fail('parameter state fields')
            m = load_float(entry['m'], p, p.shape)
            if self.r == self.n:
                result[p] = dict(m=m, h=load_float(entry['h'], p, p.shape))
                continue
            index = entry['index']
            if (not isinstance(index, torch.Tensor) or index.layout != torch.strided or
                    index.dtype != torch.int64 or index.ndim != 1):
                fail('index shape, layout or dtype')
            if index.numel() and (index[0].item() < 0 or index[-1].item() >= p.numel() or
                                  (index[1:] <= index[:-1]).any().item()):
                fail('index range or ordering')
            count += index.numel()
            result[p] = dict(m=m, h=load_float(entry['h'], p, index.shape),
                             index=index.detach().to(device=p.device, copy=True))
        if self.r != self.n and count != self.r:
            fail('sample size')
        meta = {key: load_float(t, self.params[0], torch.Size([])) for key, t in meta[0].items()}
        alpha = meta['beta'].exp().item()
        if not math.isfinite(alpha) or alpha == 0:
            fail('unrepresentable learning rate')
        self.__dict__.update(cfg, state=result, meta_state=[meta], step_count=step)
