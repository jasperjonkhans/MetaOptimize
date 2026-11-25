# Activation meta-gradients

A model with `h` hidden layers has one vector of four coefficients per hidden
layer, shared by all units in that layer and initialized to zero:

```text
A_l(x; theta_l) = ReLU(x) + theta_l[0] tanh(x) + theta_l[1] SiLU(x)
                + theta_l[2] GELU(x) + theta_l[3] x
```

Let `theta_t` stack these vectors (`m = 4h`) and let `w_t` contain the other
`n` model parameters, with `w_0` independent of the coefficients. At step `t`
(zero-indexed) the minibatch defines the scalar training loss `L_t(w, theta)`.
The base rule is plain SGD, `w_{t+1} = w_t - alpha * g_t`, with
`g_t = partial_w L_t(w_t, theta_t)`. `alpha` is the fixed weight rate; the
coefficient rule uses a separate fixed rate `eta`. There is no momentum,
weight decay, or additional state in the model or base update being
differentiated. Data and any randomness are fixed in a replay. The local loss
must be twice differentiable at the evaluated preactivations; the derivation
does not specify a classical derivative across a ReLU kink.

## From the forward objective to a causal signal

[MetaOptimize, Sections 3–4 and Algorithm 1 (Sharifnassab et al., ICML 2025)](https://proceedings.mlr.press/v267/sharifnassab25a.html)
uses a backward view: credit past hyperparameters when the affected loss becomes
available. The paper writes a future-only objective for `f_t(w_t)`, which has
no explicit dependence on the current hyperparameter, and its discount starts
at lag one. Activation coefficients affect the current forward pass, so use an
**inclusive, unnormalized** objective with relative lag weights `1, gamma,
gamma^2, ...` (`0 <= gamma <= 1`, with a finite horizon for `gamma = 1`):

```text
F_s = sum_{t=s..T} gamma^(t-s) L_t(w_t, theta_t).
```

Take partial derivatives in a replay made of **independent time-indexed
coefficient slots**. Their values at the expansion point are those of the
realized coefficient schedule, but perturbing slot `s` does not change any
other slot via a coefficient update. It does change future weights through SGD.
The contribution `gamma^(t-s) dL_t/dtheta_s` to the forward derivative of `F_s`
becomes available at step `t`. Grouping those terms by their arrival time gives

```text
z_t = sum_{s=0..t} gamma^(t-s) dL_t(w_t, theta_t)/dtheta_s
    = d_t + gamma U_t^T g_t,

d_t = partial_theta L_t(w_t, theta_t),
U_t = sum_{s<t} gamma^(t-1-s) dw_t/dtheta_s,      U_0 = 0 (n x m).
```

Equivalently, `z_t` is the derivative of the one observed loss when every prior
slot and the current slot are perturbed in the same coefficient direction,
scaled by `gamma^(t-s)`. This is an exact **conditional** derivative. Summing
across the finite horizon on one fixed schedule is a reindexing of the same
terms, not a guarantee that forward and backward *updates* generate the same
schedule. Online, `z_t` uses past-slot effects on the **current** loss; it is a
causal surrogate, not the gradient of the unknowable future objective `F_t`.

This is an Algorithm 1–style backward view, not its full coupled state
recursion. Differentiating through online coefficient updates would introduce
sensitivity of later coefficients to earlier ones. For example, even the
current loss would then have a contribution `d_t^T (dtheta_t/dtheta_s)` for
`s < t`, and the SGD derivative would include `-alpha L_{w theta,t}
(dtheta_t/dtheta_s)` at those later steps. Neither contribution is retained
here; the reference validation differentiates the conditional replay, not the
full meta dynamics.

## Trace recurrence and step timing

Let `H_t = partial_w g_t` (`n x n`) and `B_t = partial_theta g_t` (`n x m`),
both at `(w_t, theta_t)`. For `s < t` the weight sensitivity advances by
`dw_{t+1}/dtheta_s = (I - alpha H_t) dw_t/dtheta_s`. For `s = t`, the input
weights `w_t` do not depend on the current slot, so `dw_{t+1}/dtheta_t =
-alpha B_t`. Substituting into the discounted sum gives

```text
U_{t+1} = gamma (I - alpha H_t) U_t - alpha B_t
        = gamma U_t - alpha (gamma H_t U_t + B_t).
```

1. At the old `(w_t, theta_t, U_t)` evaluate the loss and obtain `g_t`, `d_t`.
   Form `z_t` using the **old** trace.
2. At that same point compute the curvature and mixed terms for `U_{t+1}`.
3. Apply `w_{t+1} = w_t - alpha g_t` and `theta_{t+1} = theta_t - eta z_t`,
   and carry `U_{t+1}` into the next step. The new coefficients must not affect
   the gradient, curvature or mixed term used in the current step.

There is no one-step credit from `B_t` in `z_t`; it first enters the indirect
signal at `t+1` with weight `gamma`. At `gamma = 0`, `z_t = d_t` and
`U_{t+1} = -alpha B_t`; this trace is unused by the signal for fixed `gamma = 0`,
so an implementation can skip second derivatives in that limit. `z_0 = d_0`
for any `gamma`.

### Scaling and curvature stability

The direct term has unit weight. The first indirect lag is weighted by `gamma`,
not by `1` as in an unnormalized future-only objective. If `gamma < 1`, multiplying
**all** terms by `1 - gamma` gives a normalized infinite-horizon convention
and is equivalent here to rescaling `eta` by `1 - gamma`, not to scaling only
one part of `z_t`. Loss reductions and coefficient sharing set the magnitude of
`d_t` and `B_t`; neither per-layer averaging nor trace normalization is implied.

At a constant Hessian, a trace mode of eigenvalue `lambda` transports old credit
with factor `gamma (1 - alpha lambda)`. It contracts if its absolute value is
less than one; positive curvature can damp or flip sign, and negative curvature
or overly large `alpha` can make it expand even with `gamma < 1`. For changing
Hessians, transport is an ordered product. A sufficient condition for a bounded
trace is a uniform bound `||gamma (I - alpha H_t)||_2 <= rho < 1` and bounded
`||B_t||_2 <= M`, giving `||U_t||_2 <= alpha M (1 - rho^t)/(1 - rho)` from
zero. This controls the trace only; it does not guarantee stability of SGD or
of the coupled coefficient trajectory for a given `eta`.

## Why the existing Hessian-free step-size trace is not enough

The [Algorithm 3 step-size implementation](algorithm3.md) estimates the signal
for a log learning rate. With plain SGD and no weight decay, changing that rate
changes the weight step by the signed update `-alpha g_t`, so its Hessian-free
trace just reuses that update and discounts old credit. Activation coefficients
instead require the direct gradient `d_t` and inject `-alpha B_t`, which is not
recoverable from `g_t` or from the weight movement. Dropping `H_t U_t` would
also change the conditional derivative; even that approximation would still
need the mixed derivative. The existing step-size trace cannot supply it.

## PyTorch API

Pass the ordinary weight leaves and activation coefficient leaves separately,
with each iterable in fixed order. For the activation above, the caller's
model supplies one zero-initialized four-element leaf per hidden layer.

```python
from meta_optimize import ActivationMetaOptimize

opt = ActivationMetaOptimize(weights, coefficients, lr=0.01, meta_lr=0.001,
                             discount=0.9)
# Each step uses one fresh scalar training loss. Do not call loss.backward().
loss = loss_fn(model(inputs), targets)
direct, indirect = opt.step(loss)
```

`step` updates both groups in place, replacing (not accumulating) `.grad`
with the detached **direct** loss partial for every supplied parameter. An
unused leaf gets a zero partial; an unused coefficient can still receive
indirect credit through the old trace. Returned `direct` and `indirect` are
flat detached tensors in coefficient input order, with logical row-major
flattening within each tensor. The coefficient update uses their **sum**;
`.grad` does not include the indirect term. No gradient clearing is required.

Use nonempty real floating trainable leaves of one dtype and device, with
non-overlapping dense strides and no shared storage. Dense transposes are
accepted; expanded tensors and strided slices with gaps are not. Don't move
or replace the leaves between steps. The loss must be a real scalar with an
autograd graph. The rates must be finite and nonnegative; `discount` is in
`[0, 1]`. This is not a
`torch.optim.Optimizer` subclass and has no scheduler, momentum, or
optimizer-checkpoint interface. It does not check for nonfinite losses,
derivatives, or updates; the caller must guard against them. Differentiation
errors are propagated before parameter, `.grad`, or trace mutation. With
positive `discount`, the model's operations must support correct second-order
autograd and the batched VJP. Run the step outside autocast and inference
mode. Use `discount=0` for plain backpropagation with two SGD rates and no
trace allocation or second derivatives.

### Vectorized implementation

The optimizer stores one detached `m x n` trace (`U_t^T`) and keeps only a
current-step graph. One batched VJP of `(g_t, d_t)` with respect to `w` with
paired seeds `(gamma U_t^T, I_m)` returns `(gamma H_t U_t + B_t)^T`: the
`j`-th seed differentiates `gamma U_t[:,j]^T g_t + d_t[j]`, holding the seed
fixed. This uses Hessian and mixed-partial symmetry. Constant and unused
first derivatives supply no second derivative. The implementation does not
materialize `H_t` or retain step graphs. Persistent trace storage is `O(nm)`.
Peak memory also includes the `m x m` identity and temporary tensors from the
batched backward pass. The update requires `m` directional products; batching
reduces dispatch overhead, not the number of directions.

## Reference check

`tests/test_activation_meta_gradients.py` compares the dense recurrence against
explicit autodiff of a replay with concatenated independent slots, and central
finite differences that perturb those slots in weighted directions. It uses
four changing float64 minibatch losses, two hidden layers, and checks both the
signal and next trace for `gamma = 0, 0.7, 1`. On CPU (Python 3.14.7, PyTorch
2.15.0+cu132), the maximum absolute errors across all checks were `2.776e-17`
against slot autodiff and `4.081e-11` against central differences. The same
suite checks the optimizer's traces, signals, updates, and `.grad` against a
separate dense recurrence (maximum absolute error `2.776e-17`) and verifies
that `discount=0` produces identical updates and gradients to ordinary
backpropagation plus SGD on both groups.

```sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_activation_meta_gradients.py' -v
```
