"""CPU-only, no downloads. Run from a Git checkout; historical code uses git show.

Optimizer-only replays identical precomputed gradients. Training times include
zero_grad + forward + MSE + backward + optimizer; data/model setup is excluded.
Each repetition resets model/optimizer, warms up, then measures the same batches.
See docs/algorithm3-validation.md: most comparisons have DIFFERENT mathematics.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
import types

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meta_optimize import MetaOptimize  # noqa: E402

BASELINE = 'd962726a7fdb4215661809c96c625fae680ed38b'
MODELS = {'tiny': (32, 32, 8, 16), 'wide': (128, 512, 16, 64)}
PAIRS = ('SGD:RMSProp', 'SGDm:Lion', 'RMSProp:RMSProp', 'AdamW:Lion',
         'AdamW:Adam', 'AdamW:fixed', 'Lion:Lion')
CONFIG = dict(alpha0=1e-3, meta_stepsize=1e-3, gamma=.9999,
              b1=.9, b2=.999, c1=.9, meta_b1=.99, meta_b2=.999,
              meta_c1=.9, weight_decay=.01, eps=1e-8)


def historical_classes(ref):
    """Read immutable main snapshots, never dirty files or a sibling worktree."""
    sha = subprocess.check_output(['git', 'rev-parse', '--verify', f'{ref}^{{commit}}'], cwd=ROOT, text=True).strip()
    result, hashes = {}, {}
    for label, path, name in (
        ('package_main', 'meta_optimize/optimizer.py', 'MetaOptimize_AdamW_Lion_hg'),
        ('hf_main', 'codes/MetaOptimize/cifar10/Optimizers/HF.py', 'HF'),
    ):
        source = subprocess.check_output(['git', 'show', f'{sha}:{path}'], cwd=ROOT)
        module = types.ModuleType(f'_benchmark_{label}')
        exec(compile(source, f'{sha}:{path}', 'exec'), module.__dict__)
        result[label] = getattr(module, name)
        hashes[label] = hashlib.sha256(source).hexdigest()
    return sha, result, hashes


def variants(base, meta):
    labels = ['algorithm3', 'hf_main']
    if base == 'AdamW' and meta in ('Lion', 'fixed'):
        labels.append('package_main')
    return labels


def make_optimizer(label, classes, model, base, meta, blocks):
    c = CONFIG
    eta = 0. if meta == 'fixed' else c['meta_stepsize']
    if label == 'algorithm3':
        opt = MetaOptimize(model.parameters(), base=base, meta=meta, stepsize_blocks=blocks,
                           **dict(c, meta_stepsize=eta))
        return opt, opt.step
    if label == 'package_main':
        common = {k: c[k] for k in ('alpha0', 'gamma', 'b1', 'b2', 'meta_b1', 'meta_c1', 'weight_decay')}
        opt = classes[label](model.parameters(), stepsize_blocks=blocks, meta_stepsize=eta, **common)
        return opt, opt.step
    base_args = dict(alg=base, momentum_param=c['b1'], normalizer_param=c['b2'],
                     Lion_beta2=c['c1'], weight_decay=c['weight_decay'])
    meta_args = dict(alg=meta, meta_stepsize=eta, momentum_param=c['meta_b1'],
                     normalizer_param=c['meta_b2'], Lion_beta2=c['meta_c1'], weight_decay=0.)
    opt = classes[label](model, blocks, c['alpha0'], base_args, meta_args, c['gamma'])
    return opt, lambda: opt.step(model)


def workload(name, seed):
    inputs, width, outputs, batch_size = MODELS[name]
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width),
                          nn.ReLU(), nn.Linear(width, outputs))
    generator = torch.Generator().manual_seed(seed + 1)
    batches = [(torch.randn(batch_size, inputs, generator=generator),
                torch.randn(batch_size, outputs, generator=generator)) for _ in range(8)]
    gradients = []
    for x, y in batches:
        model.zero_grad(set_to_none=True)
        nn.functional.mse_loss(model(x), y).backward()
        gradients.append([p.grad.detach().clone() for p in model.parameters()])
    model.zero_grad(set_to_none=True)
    return model, batches, gradients


def measure(label, classes, template, batches, gradients, base, meta, blocks, mode, warmup, steps):
    model = copy.deepcopy(template)
    optimizer, step = make_optimizer(label, classes, model, base, meta, blocks)
    params = list(model.parameters())
    elapsed = 0
    for i in range(warmup + steps):
        index = i % len(batches)
        if mode == 'optimizer':
            # Assignment intentionally outside the timer; every variant sees the SAME gradients.
            for p, g in zip(params, gradients[index]):
                p.grad = g
        start = time.perf_counter_ns()
        if mode == 'training':
            model.zero_grad(set_to_none=True)  # identical clearing protocol, including old package
            x, y = batches[index]
            nn.functional.mse_loss(model(x), y).backward()
        step()
        end = time.perf_counter_ns()
        if i >= warmup:
            elapsed += end - start
    with torch.no_grad():
        x, y = batches[0]
        loss = nn.functional.mse_loss(model(x), y).item()
        checksum = sum(p.double().sum().item() for p in params)
    if not math.isfinite(loss) or not math.isfinite(checksum):
        raise RuntimeError(f'nonfinite trajectory: {label}, {base}, {meta}, {mode}')
    return elapsed / steps / 1000, loss, checksum


def equation_check(classes, base, meta, blocks):
    """Four changing scalar-gradient steps in float64; discrepancies are not speedups."""
    torch.manual_seed(7)
    template = nn.Linear(2, 1).double()
    snapshots = {}
    for label in variants(base, meta):
        model = copy.deepcopy(template)
        optimizer, step = make_optimizer(label, classes, model, base, meta, blocks)
        for g in (1., -.5, 2., -1.):
            for i, p in enumerate(model.parameters()):
                p.grad = torch.full_like(p, g * (i + 1))
            step()
        snapshots[label] = torch.cat([p.detach().flatten() for p in model.parameters()])
    equivalent_hf = ((base in ('SGD', 'SGDm', 'Lion') and meta == 'Lion') or
                     (base in ('SGD', 'Lion') and meta == 'fixed'))
    differences = {label: (values - snapshots['algorithm3']).abs().max().item()
                   for label, values in snapshots.items()}
    if equivalent_hf:
        torch.testing.assert_close(snapshots['hf_main'], snapshots['algorithm3'], atol=1e-13, rtol=1e-13)
    return dict(hf_equivalent_equations=equivalent_hf,
                max_abs_weight_difference_after_4_steps=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', default=BASELINE)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--pairs', nargs='+', choices=PAIRS, default=list(PAIRS))
    parser.add_argument('--blocks', nargs='+', choices=('scalar', 'layerwise'), default=['scalar', 'layerwise'])
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--cpu', type=int, help='optional Linux logical CPU affinity')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error('steps/repeats/threads must be positive; warmup nonnegative')
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sha, classes, hashes = historical_classes(args.baseline)
    cpu_model = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu_model = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                          if line.startswith('model name')), cpu_model)
    report = dict(baseline_commit=sha, source_sha256=hashes,
                  algorithm3_sha256=hashlib.sha256((ROOT / 'meta_optimize/optimizer.py').read_bytes()).hexdigest(),
                  environment=dict(python=sys.version, torch=torch.__version__, platform=platform.platform(),
                                   cpu=cpu_model, affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                                   dtype='float32', threads=torch.get_num_threads(), interop_threads=1),
                  arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  config=CONFIG, notes=[
                      'Old package supports AdamW/Lion only; fixed is eta=0, not a new old-package rule.',
                      'HF epsilon=1e-10 inside sqrt is preserved, new/package epsilon=1e-8 outside.',
                      'Adam moment timing/normalization and package trace/Lion timing differ. Not pure implementation speedups.',
                      'RMSProp differs in epsilon; only SGDm/Lion and Lion/Lion here share HF equations.',
                      'Optimizer timing uses 8 precomputed gradient batches; training uses 8 seeded synthetic batches cyclically.',
                      'Every repetition resets initial weights and state; warmup is part of the trajectory, not measured.',
                      'Per-step wall time includes Python dispatch/timer overhead, excludes data loading and gradient assignment.',
                      'Fixed wraps native Torch base rules (local Lion), without traces/meta state; historical eta=0 still maintains both.',
                  ], equations={}, measurements=[])
    order_rng = random.Random(args.seed)
    for name in args.models:
        template, batches, gradients = workload(name, args.seed)
        for blocks in args.blocks:
            for pair in args.pairs:
                base, meta = pair.split(':')
                key = f'{blocks}/{pair}'
                if key not in report['equations']:
                    report['equations'][key] = equation_check(classes, base, meta, blocks)
                for mode in ('optimizer', 'training'):
                    records = {label: dict(model=name, parameters=sum(p.numel() for p in template.parameters()),
                                          batch_size=len(batches[0][0]), blocks=blocks, base=base, meta=meta,
                                          mode=mode, implementation=label, samples_us=[], final_losses=[], weight_sums=[])
                               for label in variants(base, meta)}
                    for _ in range(args.repeats):
                        labels = list(records)
                        order_rng.shuffle(labels)  # alternate order, don't always run one implementation first
                        for label in labels:
                            us, loss, checksum = measure(label, classes, template, batches, gradients,
                                                         base, meta, blocks, mode, args.warmup, args.steps)
                            records[label]['samples_us'].append(us)
                            records[label]['final_losses'].append(loss)
                            records[label]['weight_sums'].append(checksum)
                    for record in records.values():
                        record.update(median_us=statistics.median(record['samples_us']),
                                      min_us=min(record['samples_us']), max_us=max(record['samples_us']))
                        report['measurements'].append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'{len(report["measurements"])} measurement groups saved to {args.output}; baseline {sha}')


if __name__ == '__main__':
    main()
