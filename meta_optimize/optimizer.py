"""Hessian-free Algorithmus 3 mit 2x2-Approximation; siehe docs/algorithm3.md."""
import copy
import math
from numbers import Integral, Real

import torch


class _Lion(torch.optim.Optimizer):
    """Fixed-rate Lion; PyTorch does not provide a native Lion optimizer."""

    def __init__(self, params, *, lr, b1, c1, weight_decay):
        super().__init__(params, dict(lr=lr, b1=b1, c1=c1, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state['exp_avg'] = torch.zeros_like(p)
                moment = state['exp_avg']
                direction = moment.mul(group['c1']).add_(p.grad, alpha=1 - group['c1']).sign_()
                p.mul_(1 - group['lr'] * group['weight_decay']).add_(direction, alpha=-group['lr'])
                moment.mul_(group['b1']).add_(p.grad, alpha=1 - group['b1'])


class MetaOptimize:
    """Manual dense optimizer: backward(), then step(); no implicit backward.

    Base: SGD, SGDm, RMSProp, AdamW, Lion. Meta: RMSProp, Adam, Lion, fixed.
    Algorithm 3's printed OLD-moment timing is intentional, including AdamW
    and meta-Adam for adaptive meta rules. meta="fixed" instead wraps native
    Torch SGD/SGDm/RMSprop/AdamW (or local Lion), without traces or meta state.
    Only approximation="2x2" and hessian_free=True are implemented.
    Blocks count parameter tensors.
    Missing gradients freeze that parameter; inactive blocks freeze meta state.
    update_interval gates adaptive trace/meta updates on the global active-step clock.
    For k>1, one weight snapshot per parameter replaces any update history;
    boundaries also flush pending trace motion for currently missing gradients.
    Fixed optimizers ignore update_interval; adaptive bias correction uses a global clock.
    Parameters must share a real floating dtype and device. See the specification
    for the RMSProp extension, epsilon convention and checkpoint incompatibility.
    """

    _VARIANT = 'algorithm3_2x2_hf_old_moments_v1'
    _FIXED_VARIANT = 'fixed_torch_base_v1'
    _CONFIG_KEYS = ('base', 'meta', 'approximation', 'hessian_free', 'update_interval', 'alpha0',
                    'meta_stepsize', 'gamma', 'b1', 'b2', 'c1', 'meta_b1',
                    'meta_b2', 'meta_c1', 'weight_decay', 'eps')

    @staticmethod
    def _validate_modes(approximation, hessian_free):
        if approximation != '2x2' or hessian_free is not True:
            raise NotImplementedError('only approximation="2x2", hessian_free=True is implemented')

    @classmethod
    def _validate_config(cls, config):
        cls._validate_modes(config['approximation'], config['hessian_free'])
        if config['base'] not in ('SGD', 'SGDm', 'RMSProp', 'AdamW', 'Lion'):
            raise ValueError('unsupported base algorithm')
        if config['meta'] not in ('RMSProp', 'Adam', 'Lion', 'fixed'):
            raise ValueError('unsupported meta algorithm')
        k = config['update_interval']
        if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
            raise ValueError('update_interval must be a positive integer')
        for name in cls._CONFIG_KEYS[5:]:
            value = config[name]
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite real number')
            if name in ('alpha0', 'eps'):
                valid = value > 0
            elif name in ('meta_stepsize', 'weight_decay'):
                valid = value >= 0
            elif name == 'gamma':
                valid = 0 <= value <= 1
            else:
                valid = 0 <= value < 1
            if not valid:
                raise ValueError(f'{name} is outside its supported range')

    @staticmethod
    def _validate_blocks(blocks, count):
        if (not isinstance(blocks, (list, tuple)) or not blocks or
                any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in blocks) or
                sum(blocks) != count):
            raise ValueError('block sizes must be positive integers summing to the parameter count')
        return tuple(int(n) for n in blocks)

    def __init__(self, params, *, base='AdamW', meta='Lion', approximation='2x2',
                 hessian_free=True, alpha0=1e-3, meta_stepsize=1e-3,
                 stepsize_blocks='scalar', gamma=0.9999, b1=0.9, b2=0.999,
                 c1=0.9, meta_b1=0.99, meta_b2=0.999, meta_c1=0.9,
                 weight_decay=0.0, eps=1e-8, update_interval=1):
        # Modi vor dem Konsum eines Parameter-Generators oder einer Zustandsanlage prüfen.
        self._validate_modes(approximation, hessian_free)
        config = {key: value for key, value in locals().items() if key in self._CONFIG_KEYS}
        self._validate_config(config)
        config['update_interval'] = int(update_interval)
        params = list(params)
        if not params:
            raise ValueError('params must be nonempty')
        if any(not isinstance(p, torch.Tensor) or not p.is_floating_point() or
               p.layout != torch.strided for p in params):
            raise ValueError('params must be dense floating-point tensors')
        if len({id(p) for p in params}) != len(params):
            raise ValueError('params must not contain duplicate tensors')
        if any(p.device != params[0].device or p.dtype != params[0].dtype for p in params):
            raise ValueError('params must share dtype and device')
        # Blöcke zählen Parametertensoren, nicht einzelne Elemente oder Module.
        if isinstance(stepsize_blocks, str):
            if stepsize_blocks == 'scalar':
                stepsize_blocks = [len(params)]
            elif stepsize_blocks == 'layerwise':
                stepsize_blocks = [1] * len(params)
            else:
                raise ValueError('stepsize_blocks must be scalar, layerwise, or a list of sizes')
        blocks = self._validate_blocks(stepsize_blocks, len(params))
        self.params, self._block_sizes = params, blocks
        for key, value in config.items():
            setattr(self, key, value)
        self.step_count = 0
        self.base_optimizer = None
        if meta == 'fixed':
            options = dict(lr=alpha0, weight_decay=weight_decay)
            if base in ('SGD', 'SGDm'):
                self.base_optimizer = torch.optim.SGD(params, momentum=b1 if base == 'SGDm' else 0., **options)
            elif base == 'RMSProp':
                self.base_optimizer = torch.optim.RMSprop(params, alpha=b2, eps=eps, **options)
            elif base == 'AdamW':
                self.base_optimizer = torch.optim.AdamW(params, betas=(b1, b2), eps=eps, **options)
            else:
                self.base_optimizer = _Lion(params, b1=b1, c1=c1, **options)
            self.state = self.base_optimizer.state
            self.meta_state = []
            return
        self.state = {p: {key: torch.zeros_like(p) for key in ('m', 'v', 'h')} for p in params}
        if self.update_interval > 1:
            for p, state in self.state.items():
                state.update(weight_start=p.detach().clone(), interval_steps=0)
        # beta = log(alpha); exp(beta) hält die Lernrate positiv.
        self.meta_state = [dict(beta=params[0].new_tensor(math.log(alpha0)),
                                m=params[0].new_zeros(()), v=params[0].new_zeros(())) for _ in blocks]

    def _adam_direction(self, state, b1, b2):
        # Alte EMA-Momente, aber Bias-Faktoren mit dem gedruckten Index t (nicht t-1).
        m_hat = state['m'] / (1 - b1 ** self.step_count)
        v_hat = state['v'] / (1 - b2 ** self.step_count)
        return m_hat / (v_hat.sqrt() + self.eps)

    def _rms_direction(self, grad, state, b2):
        # RMSProp-Erweiterung: aktuelles zweites Moment, bias-korrigiert wie bei HF.
        state['v'].mul_(b2).addcmul_(grad, grad, value=1 - b2)
        return grad / ((state['v'] / (1 - b2 ** self.step_count)).sqrt() + self.eps)

    def _base_update(self, p, grad, state, alpha):
        alg, moment = self.base, state['m']
        if alg == 'SGD':
            direction = grad
        elif alg == 'SGDm':
            direction = moment
        elif alg == 'Lion':
            direction = (self.c1 * moment + (1 - self.c1) * grad).sign()
        elif alg == 'RMSProp':
            direction = self._rms_direction(grad, state, self.b2)
        else:
            direction = self._adam_direction(state, self.b1, self.b2)
        # Tatsächlicher Gewichtsschritt Δw, einschließlich entkoppeltem Weight Decay.
        delta = direction.mul(-alpha)
        if self.weight_decay:
            delta.addcmul_(p, alpha, value=-self.weight_decay)
        # Momente erst NACH der Richtungswahl fortschreiben: m[t+1] = ρ m[t] + (1-ρ)g.
        if alg in ('SGDm', 'Lion', 'AdamW'):
            moment.mul_(self.b1).add_(grad, alpha=1 - self.b1)
        if alg == 'AdamW':
            state['v'].mul_(self.b2).addcmul_(grad, grad, value=1 - self.b2)
        p.add_(delta)
        # k=1 behält die ursprüngliche Rechenreihenfolge einschließlich Rundung.
        if self.update_interval == 1:
            state['h'].mul_(self.gamma * (1 - self.weight_decay * alpha)).add_(delta)
        else:
            state['interval_steps'] += 1

    def _current_trace(self, p, alpha):
        state = self.state[p]
        if self.update_interval == 1 or state['interval_steps'] == 0:
            return state['h']
        n = state['interval_steps']
        a = self.gamma * (1 - self.weight_decay * alpha)
        # Geometrische Summe per Verdopplung: O(log n), stabil auch bei a=1 oder a<0.
        power, total = torch.ones_like(a), torch.zeros_like(a)
        block_power, block_sum = a, torch.ones_like(a)
        remaining = n
        while remaining:
            if remaining & 1:
                total = total + power * block_sum
                power = power * block_power
            remaining >>= 1
            if remaining:
                block_sum = block_sum * (1 + block_power)
                block_power = block_power.square()
        return (p - state['weight_start']).mul_(total / n).addcmul_(state['h'], power)

    def _meta_update(self, state, z):
        if self.meta == 'Lion':
            direction = (self.meta_c1 * state['m'] + (1 - self.meta_c1) * z).sign()
        elif self.meta == 'Adam':
            direction = self._adam_direction(state, self.meta_b1, self.meta_b2)
        else:
            direction = self._rms_direction(z, state, self.meta_b2)
        # Meta-Abstieg auf β: negatives Vorzeichen passend zum vorzeichenbehafteten Trace.
        state['beta'].add_(direction, alpha=-self.meta_stepsize)
        if self.meta in ('Lion', 'Adam'):
            state['m'].mul_(self.meta_b1).add_(z, alpha=1 - self.meta_b1)
        if self.meta == 'Adam':
            state['v'].mul_(self.meta_b2).addcmul_(z, z, value=1 - self.meta_b2)

    @torch.no_grad()
    def step(self):
        """Consume pre-update gradients; adaptive trace/meta updates occur every k active calls."""
        self._validate_modes(self.approximation, self.hessian_free)
        if any(p.grad is not None and p.grad.layout != torch.strided for p in self.params):
            raise ValueError('sparse gradients are not supported')
        if not any(p.grad is not None for p in self.params):
            return
        self.step_count += 1
        if self.base_optimizer is not None:
            return self.base_optimizer.step()
        boundary = self.step_count % self.update_interval == 0
        offset = 0
        for size, meta_state in zip(self._block_sizes, self.meta_state):
            members = self.params[offset:offset + size]
            active = [p for p in members if p.grad is not None]
            offset += size
            if not active and not (boundary and self.update_interval > 1):
                continue
            # Basis- und Trace-Update nutzen noch die Lernrate vor dem Meta-Schritt.
            alpha = meta_state['beta'].exp()
            if boundary:
                # Vor dem Basisschritt: rekonstruierte h und aktuelles g am selben w.
                z = sum((torch.dot(self._current_trace(p, alpha).reshape(-1), p.grad.reshape(-1))
                         for p in active), meta_state['beta'].new_zeros(()))
            for p in active:
                self._base_update(p, p.grad, self.state[p], alpha)
            if boundary and self.update_interval > 1:
                for p in members:
                    state = self.state[p]
                    if state['interval_steps']:
                        # Volle Intervallbewegung; h bleibt über Grenzen hinweg erhalten.
                        state['h'].copy_(self._current_trace(p, alpha))
                        state['weight_start'].copy_(p)
                        state['interval_steps'] = 0
            if boundary and active:
                self._meta_update(meta_state, z)

    def zero_grad(self, set_to_none=True):
        """Clear gradients; a zero gradient is active, None is not."""
        self._validate_modes(self.approximation, self.hessian_free)
        if self.base_optimizer is not None:
            return self.base_optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.detach_()
                    p.grad.zero_()

    def get_learning_rates(self):
        """One rate per block, for the NEXT step (conversion may synchronize a device)."""
        if self.base_optimizer is not None:
            return [self.base_optimizer.param_groups[0]['lr']] * len(self._block_sizes)
        return [s['beta'].exp().item() for s in self.meta_state]

    def state_dict(self):
        """Independent optimizer snapshot; excludes weights, gradients and RNG."""
        def clone(state):
            return {k: v.detach().clone() if isinstance(v, torch.Tensor) else v for k, v in state.items()}

        fixed = self.base_optimizer is not None
        return dict(version=1, variant=self._FIXED_VARIANT if fixed else self._VARIANT,
                    step_count=self.step_count,
                    param_shapes=[tuple(p.shape) for p in self.params],
                    block_sizes=list(self._block_sizes),
                    hyperparameters={k: getattr(self, k) for k in self._CONFIG_KEYS},
                    state=copy.deepcopy(self.base_optimizer.state_dict()) if fixed else
                          [clone(self.state[p]) for p in self.params],
                    meta_state=[clone(s) for s in self.meta_state])

    @torch.no_grad()
    def load_state_dict(self, checkpoint):
        """Restore state AND configuration atomically; reject historical checkpoints.

        Shapes/block sizes must match; preserve parameter order. Tensors are copied
        to the destination dtype/device. Same-shaped reorderings cannot be detected.
        """
        self._validate_modes(self.approximation, self.hessian_free)

        def fail(message):
            raise ValueError(f'invalid optimizer checkpoint: {message}')

        if not isinstance(checkpoint, dict) or set(checkpoint) != {
                'version', 'variant', 'step_count', 'param_shapes', 'block_sizes',
                'hyperparameters', 'state', 'meta_state'}:
            fail('schema')
        config = checkpoint['hyperparameters']
        if not isinstance(config, dict):
            fail('hyperparameters')
        config = dict(config)
        config.setdefault('update_interval', 1)  # Algorithmus-3-Checkpoints vor der Intervalloption.
        if set(config) != set(self._CONFIG_KEYS):
            fail('hyperparameters')
        self._validate_config(config)
        config['update_interval'] = int(config['update_interval'])
        variant = self._FIXED_VARIANT if config['meta'] == 'fixed' else self._VARIANT
        if type(checkpoint['version']) is not int or checkpoint['version'] != 1 or checkpoint['variant'] != variant:
            fail('unsupported version or variant')
        if checkpoint['param_shapes'] != [tuple(p.shape) for p in self.params]:
            fail('parameter layout mismatch')
        if self._validate_blocks(checkpoint['block_sizes'], len(self.params)) != self._block_sizes:
            fail('block layout mismatch')
        if type(checkpoint['step_count']) is not int or checkpoint['step_count'] < 0:
            fail('step_count must be a nonnegative integer')

        if config['meta'] == 'fixed':
            candidate = MetaOptimize(self.params, stepsize_blocks=self._block_sizes, **config)
            saved = checkpoint['state']
            expected_groups = candidate.base_optimizer.state_dict()['param_groups']
            if (checkpoint['meta_state'] != [] or not isinstance(saved, dict) or
                    set(saved) != {'state', 'param_groups'} or saved['param_groups'] != expected_groups or
                    not isinstance(saved['state'], dict)):
                fail('fixed optimizer schema or configuration')
            fields = {'SGD': set(), 'SGDm': {'momentum_buffer'},
                      'RMSProp': {'step', 'square_avg'},
                      'AdamW': {'step', 'exp_avg', 'exp_avg_sq'}, 'Lion': {'exp_avg'}}[config['base']]
            for index, entry in saved['state'].items():
                if (type(index) is not int or not 0 <= index < len(self.params) or
                        not isinstance(entry, dict) or set(entry) != fields):
                    fail('fixed optimizer state fields')
                for key, value in entry.items():
                    shape = torch.Size([]) if key == 'step' else self.params[index].shape
                    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or
                            not value.is_floating_point() or value.shape != shape or
                            not torch.isfinite(value).all().item()):
                        fail('fixed state tensor shape, layout or value')
                    if key in ('step', 'square_avg', 'exp_avg_sq') and (value < 0).any().item():
                        fail('negative fixed step or second moment')
            candidate.base_optimizer.load_state_dict(copy.deepcopy(saved))
            candidate.state = candidate.base_optimizer.state
            if any(not torch.isfinite(value).all().item()
                   for state in candidate.state.values() for value in state.values()):
                fail('fixed state not representable in destination dtype')
            candidate.step_count = checkpoint['step_count']
            self.__dict__.update(candidate.__dict__)
            return
        if self.base_optimizer is not None:
            candidate = MetaOptimize(self.params, stepsize_blocks=self._block_sizes, **config)
            candidate.load_state_dict(checkpoint)
            self.__dict__.update(candidate.__dict__)
            return

        def entries(saved, templates):
            if not isinstance(saved, list) or len(saved) != len(templates):
                fail('state count')
            result = []
            for entry, template in zip(saved, templates):
                if not isinstance(entry, dict) or set(entry) != set(template):
                    fail('state fields')
                loaded = {}
                for key, expected in template.items():
                    value = entry[key]
                    if key == 'interval_steps':
                        phase = checkpoint['step_count'] % config['update_interval']
                        if type(value) is not int or not 0 <= value <= phase:
                            fail('interval_steps outside current interval')
                        loaded[key] = value
                        continue
                    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or
                            not value.is_floating_point() or value.shape != expected.shape or
                            not torch.isfinite(value).all().item()):
                        fail('state tensor shape, layout or value')
                    value = value.detach().to(device=expected.device, dtype=expected.dtype).clone()
                    if not torch.isfinite(value).all().item():
                        fail('state tensor not representable in destination dtype')
                    if key == 'v' and (value < 0).any().item():
                        fail('negative second moment')
                    if key == 'beta' and (not torch.isfinite(value.exp()).item() or value.exp().item() == 0):
                        fail('unrepresentable learning rate')
                    loaded[key] = value
                result.append(loaded)
            return result

        templates = [dict.fromkeys(('m', 'v', 'h'), p) for p in self.params]
        if config['update_interval'] > 1:
            for p, template in zip(self.params, templates):
                template.update(weight_start=p, interval_steps=0)
        state = entries(checkpoint['state'], templates)
        meta_state = entries(checkpoint['meta_state'], self.meta_state)
        # Erst nach vollständiger Prüfung übernehmen, ohne Aliasing des Checkpoints.
        for key, value in config.items():
            setattr(self, key, value)
        self.step_count = checkpoint['step_count']
        self.state = dict(zip(self.params, state))
        self.meta_state = meta_state
