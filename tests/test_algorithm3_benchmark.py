"""The benchmark itself must exercise pinned sources and reproducible workloads."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_benchmark_smoke(tmp_path):
    output = tmp_path / 'cpu.json'
    subprocess.run([sys.executable, str(ROOT / 'benchmarks/algorithm3_cpu.py'),
                    '--models', 'tiny', '--warmup', '1', '--steps', '2',
                    '--repeats', '2', '--output', str(output)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    report = json.loads(output.read_text())
    assert report['baseline_commit'] == 'd962726a7fdb4215661809c96c625fae680ed38b'
    assert set(report['source_sha256']) == {'package_main', 'hf_main'}
    assert len(report['measurements']) == 64
    assert {r['mode'] for r in report['measurements']} == {'optimizer', 'training'}
    for row in report['measurements']:
        assert len(row['samples_us']) == 2
        assert 0 < row['min_us'] <= row['median_us'] <= row['max_us']
        assert row['final_losses'][0] == row['final_losses'][1]
        assert row['weight_sums'][0] == row['weight_sums'][1]
    for blocks in ('scalar', 'layerwise'):
        for pair in ('SGDm:Lion', 'Lion:Lion'):
            check = report['equations'][f'{blocks}/{pair}']
            assert check['hf_equivalent_equations']
            assert check['max_abs_weight_difference_after_4_steps']['hf_main'] < 1e-13
        check = report['equations'][f'{blocks}/AdamW:Lion']
        assert not check['hf_equivalent_equations']
        for implementation in ('package_main', 'hf_main'):
            assert check['max_abs_weight_difference_after_4_steps'][implementation] > 1e-4


@pytest.mark.parametrize('flag,value', [('--steps', '0'), ('--repeats', '0'), ('--warmup', '-1')])
def test_invalid_benchmark_arguments_do_not_write(tmp_path, flag, value):
    output = tmp_path / 'invalid.json'
    result = subprocess.run([sys.executable, str(ROOT / 'benchmarks/algorithm3_cpu.py'),
                             flag, value, '--output', str(output)],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2
    assert not output.exists()
