"""Conditional activation meta-gradients for plain SGD."""

import math
from numbers import Real

import torch


def _is_non_overlapping_dense(p):
    expected_stride = 1
    for stride, size in sorted(zip(p.stride(), p.shape)):
        if size == 1:
            continue
        if stride != expected_stride:
            return False
        expected_stride *= size
    return True


class ActivationMetaOptimize:
    """Update weights and activation coefficients from one fresh scalar loss.

    Pass separate iterables of trainable leaves in fixed order. ``step(loss)``
    overwrites their .grad fields with direct partials and returns the detached
    flat direct and indirect components of the coefficient update signal.
    """

    def __init__(self, weights, coefficients, *, lr, meta_lr, discount):
        for name, value in (('lr', lr), ('meta_lr', meta_lr), ('discount', discount)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite real number')
            if value < 0 or (name == 'discount' and value > 1):
                raise ValueError(f'{name} is outside its supported range')

        self._weights, self._coefficients = tuple(weights), tuple(coefficients)
        if not self._weights or not self._coefficients:
            raise ValueError('weights and coefficients must both be nonempty')
        self._params = self._weights + self._coefficients
        if any(not isinstance(p, torch.Tensor) or p.layout != torch.strided
               or not p.is_floating_point() or not p.is_leaf or not p.requires_grad
               or p.numel() == 0 or p.is_meta or p.is_inference() for p in self._params):
            raise ValueError('parameters must be nonempty dense real floating trainable leaves')
        if any(not _is_non_overlapping_dense(p) for p in self._params):
            raise ValueError('parameter strides must be non-overlapping and dense')
        first = self._weights[0]
        if any(p.dtype != first.dtype or p.device != first.device for p in self._params):
            raise ValueError('parameters must share dtype and device')
        storages = (p.untyped_storage() for p in self._params)
        ranges = sorted((s.data_ptr(), s.data_ptr() + s.nbytes()) for s in storages)
        if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
            raise ValueError('weights and coefficients must have disjoint storage, without duplicates')

        self._lr, self._meta_lr, self._discount = float(lr), float(meta_lr), float(discount)
        self._weight_sizes = tuple(w.numel() for w in self._weights)
        self._coefficient_sizes = tuple(c.numel() for c in self._coefficients)
        self._trace = (first.new_zeros(sum(self._coefficient_sizes), sum(self._weight_sizes))
                       if self._discount else None)

    @torch.no_grad()
    def step(self, loss):
        if (not isinstance(loss, torch.Tensor) or loss.ndim != 0
                or not loss.is_floating_point() or not loss.requires_grad):
            raise ValueError('loss must be a real scalar tensor with gradients enabled')
        gradients = torch.autograd.grad(loss, self._params, allow_unused=True,
                                        create_graph=self._trace is not None)
        if any(g is not None and g.layout != torch.strided for g in gradients):
            raise ValueError('sparse gradients are not supported')
        partials = tuple(torch.zeros_like(p) if g is None else g.detach().clone()
                         for p, g in zip(self._params, gradients))
        count = len(self._weights)
        direct = torch.cat([g.reshape(-1) for g in partials[count:]])
        indirect = torch.zeros_like(direct)
        next_trace = self._trace
        if self._trace is not None:
            transport = self._discount * self._trace
            indirect = transport @ torch.cat([g.reshape(-1) for g in partials[:count]])
            next_trace = self._curvature_update(gradients, transport)

        signal = (direct + indirect).split(self._coefficient_sizes)
        # Delay mutations until both derivative passes succeed.
        for p, g in zip(self._params, partials):
            p.grad = g
        if self._lr:
            for w, g in zip(self._weights, partials):
                w.add_(g, alpha=-self._lr)
        if self._meta_lr:
            for c, z in zip(self._coefficients, signal):
                c.add_(z.reshape(c.shape), alpha=-self._meta_lr)
        self._trace = next_trace
        return direct, indirect

    def _curvature_update(self, gradients, transport):
        m = transport.shape[0]
        weight_seeds = transport.split(self._weight_sizes, dim=1)
        coefficient_seeds = torch.eye(m, dtype=transport.dtype, device=transport.device)
        seeds = weight_seeds + coefficient_seeds.split(self._coefficient_sizes, dim=1)
        # Constant or unused gradient outputs have zero second derivative.
        terms = [(g, seed.reshape(m, *p.shape))
                 for p, g, seed in zip(self._params, gradients, seeds)
                 if g is not None and g.requires_grad]
        if not terms:
            return transport
        outputs, cotangents = zip(*terms)
        blocks = torch.autograd.grad(outputs, self._weights, grad_outputs=cotangents,
                                     allow_unused=True, is_grads_batched=True)
        return torch.cat([
            seed if block is None else seed - self._lr * block.reshape(m, -1)
            for seed, block in zip(weight_seeds, blocks)
        ], dim=1)
