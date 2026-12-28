import numpy as np
import pytest

from inferlab import (
    BenchmarkResult,
    ModelConfig,
    benchmark_generate,
    init_params,
    parameter_bytes,
)


@pytest.fixture
def config():
    return ModelConfig(
        vocab_size=16, dim=8, n_layers=2, n_heads=2, max_seq_len=12, mlp_dim=16
    )


@pytest.fixture
def params(config):
    return init_params(config, seed=0)


def test_benchmark_result_fields_and_relations(config, params):
    prompt = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    result = benchmark_generate(params, config, prompt, steps=4, use_cache=True)
    assert isinstance(result, BenchmarkResult)
    assert result.use_cache is True
    assert result.batch_size == 2
    assert result.prompt_len == 3
    assert result.steps == 4
    assert result.ttft_ms > 0
    assert result.decode_ms_per_token > 0
    assert result.total_ms >= result.ttft_ms
    assert result.tokens_per_second == pytest.approx(
        result.batch_size * 1000.0 / result.decode_ms_per_token
    )
    assert result.weight_bytes == parameter_bytes(params)
    assert result.peak_bytes > 0


def test_benchmark_uncached_and_warmup(config, params):
    prompt = np.array([[1, 2, 3]], dtype=np.int64)
    result = benchmark_generate(
        params, config, prompt, steps=3, use_cache=False, warmup=1
    )
    assert result.use_cache is False
    assert result.batch_size == 1
    assert result.tokens_per_second > 0


def test_benchmark_max_sequence_fits(config, params):
    prompt = np.array([[1, 2, 3]], dtype=np.int64)
    result = benchmark_generate(params, config, prompt, steps=config.max_seq_len - 2)
    assert result.steps == config.max_seq_len - 2


def test_benchmark_validation(config, params):
    prompt = np.array([[1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="steps"):
        benchmark_generate(params, config, prompt, steps=1)
    with pytest.raises(ValueError, match="steps"):
        benchmark_generate(params, config, prompt, steps=True)
    with pytest.raises(ValueError, match="warmup"):
        benchmark_generate(params, config, prompt, steps=2, warmup=-1)
    with pytest.raises(TypeError, match="use_cache"):
        benchmark_generate(params, config, prompt, steps=2, use_cache=0)
    with pytest.raises(ValueError, match="max_seq_len"):
        benchmark_generate(params, config, prompt, steps=config.max_seq_len)
    with pytest.raises(TypeError, match="integer dtype"):
        benchmark_generate(params, config, np.ones((1, 2)), steps=2)
