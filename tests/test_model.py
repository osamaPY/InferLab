import numpy as np
import pytest

from inferlab import (
    KVCache,
    ModelConfig,
    forward,
    generate,
    init_params,
    new_cache,
    param_shapes,
    parameter_bytes,
    sequence_nll,
)


@pytest.fixture
def config():
    return ModelConfig(
        vocab_size=16, dim=8, n_layers=2, n_heads=2, max_seq_len=12, mlp_dim=16
    )


@pytest.fixture
def params(config):
    return init_params(config, seed=3)


def test_config_validation():
    with pytest.raises(ValueError, match="dim"):
        ModelConfig(vocab_size=8, dim=10, n_layers=1, n_heads=3, max_seq_len=8, mlp_dim=8)
    with pytest.raises(ValueError, match="n_layers"):
        ModelConfig(vocab_size=8, dim=8, n_layers=0, n_heads=2, max_seq_len=8, mlp_dim=8)
    with pytest.raises(ValueError, match="positive integer"):
        ModelConfig(vocab_size=8, dim=8, n_layers=True, n_heads=2, max_seq_len=8, mlp_dim=8)
    with pytest.raises(ValueError, match="eps"):
        ModelConfig(
            vocab_size=8, dim=8, n_layers=1, n_heads=2, max_seq_len=8, mlp_dim=8, eps=0.0
        )
    with pytest.raises(TypeError, match="eps"):
        ModelConfig(
            vocab_size=8, dim=8, n_layers=1, n_heads=2, max_seq_len=8, mlp_dim=8, eps=True
        )


def test_param_shapes_and_init(config, params):
    shapes = param_shapes(config)
    assert set(params) == set(shapes)
    for name, shape in shapes.items():
        assert params[name].shape == shape
        assert params[name].dtype == np.float32
    assert np.all(np.isfinite(params["lm_head"]))
    assert not np.array_equal(params["lm_head"], init_params(config, seed=4)["lm_head"])
    assert np.array_equal(params["layers.0.ln1_g"], init_params(config, seed=3)["layers.0.ln1_g"])
    assert parameter_bytes(params) == sum(v.nbytes for v in params.values())


def test_forward_shape_and_finiteness(config, params):
    ids = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    logits = forward(params, config, ids)
    assert logits.shape == (2, 3, config.vocab_size)
    assert np.all(np.isfinite(logits))


def test_forward_validation(config, params):
    with pytest.raises(TypeError, match="integer dtype"):
        forward(params, config, np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        forward(params, config, np.array([1, 2, 3]))
    with pytest.raises(ValueError, match="shape"):
        forward(params, config, np.zeros((1, 0), dtype=np.int64))
    with pytest.raises(ValueError, match="vocab_size"):
        forward(params, config, np.array([[config.vocab_size]]))
    with pytest.raises(ValueError, match="vocab_size"):
        forward(params, config, np.array([[-1]]))
    with pytest.raises(ValueError, match="max_seq_len"):
        forward(params, config, np.ones((1, config.max_seq_len + 1), dtype=np.int64))


def test_causal_mask_hides_future_tokens(config, params):
    ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
    changed = ids.copy()
    changed[0, 2] = 7
    base = forward(params, config, ids)
    other = forward(params, config, changed)
    assert np.allclose(base[:, :2, :], other[:, :2, :], atol=1e-6)
    assert not np.allclose(base[:, 2:, :], other[:, 2:, :])


def test_batch_forward_matches_single(config, params):
    ids = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    batched = forward(params, config, ids)
    for row in range(2):
        single = forward(params, config, ids[row : row + 1])
        assert np.allclose(batched[row : row + 1], single, atol=1e-5)


def test_cache_matches_full_forward(config, params):
    prompt = np.array([[1, 2, 3, 4]], dtype=np.int64)
    step = np.array([[5]], dtype=np.int64)
    full = forward(params, config, np.concatenate([prompt, step], axis=1))

    cache = new_cache(config, 1)
    assert isinstance(cache, KVCache)
    forward(params, config, prompt, cache)
    assert cache.length == 4
    cached = forward(params, config, step, cache)
    assert cache.length == 5
    assert np.allclose(cached[:, -1, :], full[:, -1, :], atol=1e-5)


def test_cache_validation(config, params):
    cache = new_cache(config, 2)
    forward(params, config, np.ones((2, 3), dtype=np.int64), cache)
    with pytest.raises(ValueError, match="batch size"):
        forward(params, config, np.ones((1, 1), dtype=np.int64), cache)
    with pytest.raises(TypeError, match="KVCache"):
        forward(params, config, np.ones((2, 1), dtype=np.int64), cache={})
    bad = new_cache(config, 1)
    bad.keys = bad.keys[:-1]
    with pytest.raises(ValueError, match="layer count"):
        forward(params, config, np.ones((1, 1), dtype=np.int64), bad)
    negative = new_cache(config, 1)
    negative.length = -1
    with pytest.raises(ValueError, match="cache length"):
        forward(params, config, np.ones((1, 1), dtype=np.int64), negative)
    with pytest.raises(ValueError, match="max_seq_len"):
        forward(params, config, np.ones((2, config.max_seq_len), dtype=np.int64), cache)


def test_generate_cached_and_uncached_agree(config, params):
    prompt = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    cached = generate(params, config, prompt, steps=4, use_cache=True)
    plain = generate(params, config, prompt, steps=4, use_cache=False)
    assert cached.shape == (2, 4)
    assert np.array_equal(cached, plain)


def test_generate_validation(config, params):
    prompt = np.array([[1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="steps"):
        generate(params, config, prompt, steps=0)
    with pytest.raises(ValueError, match="steps"):
        generate(params, config, prompt, steps=True)
    with pytest.raises(TypeError, match="use_cache"):
        generate(params, config, prompt, steps=1, use_cache=1)
    with pytest.raises(ValueError, match="max_seq_len"):
        generate(params, config, prompt, steps=config.max_seq_len)


def test_sequence_nll_matches_manual_cross_entropy(config, params):
    ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
    logits = forward(params, config, ids)[:, :-1, :].astype(np.float64)
    expected = 0.0
    for pos, target in enumerate(ids[0, 1:], start=0):
        row = logits[0, pos]
        log_z = row.max() + np.log(np.exp(row - row.max()).sum())
        expected -= (row[target] - log_z)
    expected /= 3
    assert sequence_nll(params, config, ids) == pytest.approx(expected, rel=1e-6)


def test_sequence_nll_validation(config, params):
    with pytest.raises(ValueError, match="2 tokens"):
        sequence_nll(params, config, np.array([[1]]))
    with pytest.raises(ValueError, match="max_seq_len"):
        sequence_nll(params, config, np.ones((1, config.max_seq_len + 1), dtype=np.int64))
    with pytest.raises(TypeError, match="integer dtype"):
        sequence_nll(params, config, np.ones((1, 3)))
