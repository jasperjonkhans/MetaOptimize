# MetaOptimize

This repository is a fork of [sabersalehk/MetaOptimize](https://github.com/sabersalehk/MetaOptimize).
See the [upstream README](https://github.com/sabersalehk/MetaOptimize#readme)
for the original project.

Research code for online step-size adaptation. The public PyTorch API is
`MetaOptimize`: a shared implementation of Algorithm 3 with independent base
(SGD, SGDm, RMSProp, AdamW, Lion) and meta (RMSProp, Adam, Lion, fixed) rules.
Only `approximation="2x2"` and `hessian_free=True` are implemented; both are
defaults. Other modes raise `NotImplementedError` before state changes.

For adaptive meta rules, the printed **old-moment** timing is intentional:
AdamW is not PyTorch AdamW, and its first step only applies weight decay.
With `meta="fixed"`, the class instead wraps the corresponding native Torch
optimizer (local Lion implementation), with no traces or meta state. See the
[Algorithm 3 specification and migration](docs/algorithm3.md), including the
explicit epsilon/RMSProp extensions and differences from the historical code.
The unchanged experimental HF and optional JAX implementations remain research
baselines, not alternate exports of the new API.

## Install and runtime

From the repository root:

```sh
python -m pip install .                 # PyTorch library only
python -m pip install '.[jax]'          # optional JAX/Optax optimizer
python -m pip install '.[experiments,test]' # offline experiment tests
```

Choose matching Torch/Torchvision builds for your platform first. The checked
CPU reference is Python 3.13.5, Torch 2.8.0+cpu, Torchvision 0.23.0+cpu,
NumPy 2.5.4, JAX 0.6.2, Optax 0.2.5 and Chex 0.1.90. These are validation
versions, not a recovered historical paper environment. Metadata permits Python
3.9+ for the core; other versions/platforms and optional dependency combinations
have not all been tested. JAX 0.6.2 requires Python 3.10+.
[Environment setup](docs/validation.md) records the reference install.

The manual core requires Torch >=2.0. Experiments and tests require Torch >=2.3
for `torch.amp.GradScaler(device)`; the test extra requires pytest >=8.2 for
`importorskip(..., exc_type=ModuleNotFoundError)`. These are API-based minimums,
not claims that Torch 2.3 was executed; Torch 2.8 remains the tested reference.

Optional extras: `jax-demo` adds Haiku/TensorFlow for the download-dependent
JAX MNIST demo; `tracking` adds W&B; `export` adds Transformers/Safetensors
for Hugging Face conversion. None is needed for the manual PyTorch core.
The qualified JAX module import also loads the package's Torch export.

## Manual PyTorch usage (no downloads)

```python
import torch
from meta_optimize import MetaOptimize

model = torch.nn.Linear(3, 1)
optimizer = MetaOptimize(
    model.parameters(), base="AdamW", meta="Lion", alpha0=1e-3, meta_stepsize=1e-3,
    stepsize_blocks="scalar", update_interval=1,  # k; use e.g. 4 for interval updates
)
x, y = torch.ones(4, 3), torch.zeros(4, 1)
optimizer.zero_grad()
loss = torch.nn.functional.mse_loss(model(x), y)
loss.backward()
optimizer.step()
```

This is a manual research optimizer, not a `torch.optim.Optimizer` subclass.
Do not assume native scheduler, Trainer, GradScaler, closure, or dynamic
`add_param_group` interoperability. Dense real parameters/gradients are the
supported path, with a shared dtype/device; sparse gradients are rejected before
updates. Groups count parameter **tensors**, not scalar elements: `scalar`,
`layerwise`, or an explicit positive size list. `zero_grad()` sets gradients to
`None`; pass `set_to_none=False` to zero existing gradients instead. Missing and
zero-valued gradients have different state timing.
`update_interval=k` (positive integer, default `1`) updates the adaptive HF trace
and meta state only at every k-th active step; base training still runs every step.
With `meta="fixed"`, this option has no effect. At a boundary the meta signal
uses a reconstructed trace and gradient at the same
pre-update weights; the stored post-update trace uses the full interval movement.
No trace reset, update history or differentiation through intermediate steps is
needed. For k>1, storage adds one weight snapshot per parameter, independent of k.
See [interval equations and timing](docs/algorithm3.md#updateintervall-k).
`state_dict()` / `load_state_dict()` preserve optimizer/meta state, not model,
RNG or data position. A weight-only load is a warmstart, not optimizer-state resume.
With `meta="fixed"`, `base_optimizer` exposes the underlying Torch optimizer;
`step`, `zero_grad`, learning-rate reporting and checkpoints stay available on
the wrapper. SGDm uses Torch momentum `b1`, RMSprop uses `alpha=b2`, and AdamW
uses `betas=(b1,b2)`. These are native Torch rules, not the adaptive path's
old-moment rules. Fixed checkpoints from before this change are incompatible.
Experiment wrappers have a separate `step(model, loss=None)` protocol; do not
substitute that interface for this class's `step()`.

The old class export and its checkpoint format are intentionally removed, not
aliased. The example above replaces the embedded download-dependent MNIST demo.
See [new test results and CPU timings](docs/algorithm3-validation.md).

## Sampled sensitivity traces

[SampledMetaLion](meta_optimize/trace_sampling.py) is an opt-in variant of scalar,
Hessian-free Lion+Lion (`update_interval=1`). It draws `r` coordinates uniformly
without replacement once per run and uses `n/r` times their trace–gradient dot
product to update the global learning rate. All weights and Lion momentum
still update densely; only the trace storage and its coordinate updates shrink.

```python
from meta_optimize.trace_sampling import SampledMetaLion

optimizer = SampledMetaLion(model.parameters(), seed=7, alpha0=1e-4)
```

The manual training loop is the same as above. The default budget is
`r = min(n, ceil(254 * sqrt(n / 25348)))`, where `n` counts scalar weight and bias
coordinates. Pass `trace_size=r` to choose another budget; `r=n` uses the native
dense update. Use the same parameter layout and trace size when loading an
optimizer snapshot; its stored indices supersede the constructor seed.

## Experiments and tests

Active extracted sources are under `codes/MetaOptimize/{cifar10,imagenet,tinystories}`;
each entry point is **`train.py`**, run from its own experiment directory.
See [experiment commands and reproducibility limits](docs/experiments.md),
[provenance](docs/provenance.md), and [offline checks](docs/validation.md).
For example, inspect a trainer without downloading a dataset:

```sh
(cd codes/MetaOptimize/cifar10 && python train.py --help)
```

The immutable original supervised snapshot is `codes/Supervised_tasks.zip`.
Do not extract it over the patched active sources. The supplied
`codes/Continual_CIFAR100_experiments.zip` contains only CRLF, not an archive:
Continual-CIFAR100 code is missing external input and cannot be reproduced
from this repository. Unit tests and synthetic runs do not reproduce paper
curves or validate full external-dataset/LLM training.

## Citation

```bibtex
@article{sharifnassab2024metaoptimize,
  title={Metaoptimize: A framework for optimizing step sizes and other meta-parameters},
  author={Sharifnassab, Arsalan and Salehkaleybar, Saber and Sutton, Richard},
  journal={International Conference on Machine Learning (ICML)},
  url={https://arxiv.org/pdf/2402.02342},
  year={2025}
}
```
