import numpy as np
import pytest

from inferlab import (
    ModelConfig,
    dequantize_int8,
    forward,
    init_params,
    quantize_int8,
    quantize_params,
    sequence_nll,
)


def test_quantize_rounds_within_bound():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=(6, 5)).astype(np.float32)
    codes, scales = quantize_int8(x)
    assert codes.shape == x.shape
    assert codes.dtype == np.int8
    assert scales.shape == (6,)
    assert np.all(scales > 0)
    rebuilt = dequantize_int8(codes, scales)
    max_abs = np.max(np.abs(x), axis=1)
    bound = max_abs[:, None] / 254.0 + 1e-7
    assert np.all(np.abs(x - rebuilt) <= bound)


def test_quantize_representable_row():
    x = np.array([[0.0, 1.0, -1.0]], dtype=np.float32)
    codes, scales = quantize_int8(x)
    assert np.array_equal(codes, np.array([[0, 127, -127]], dtype=np.int8))
    assert np.allclose(dequantize_int8(codes, scales), x, atol=1e-6)


def test_quantize_zero_row():
    x = np.zeros((2, 3), dtype=np.float32)
    codes, scales = quantize_int8(x)
    assert np.all(codes == 0)
    assert np.all(scales == 1.0)
    assert np.all(dequantize_int8(codes, scales) == 0.0)


def test_quantize_validation():
    with pytest.raises(ValueError, match="2-D"):
        quantize_int8(np.zeros(4, dtype=np.float32))
    with pytest.raises(TypeError, match="floating"):
        quantize_int8(np.zeros((2, 2), dtype=np.int64))
    bad = np.array([[1.0, np.nan]], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        quantize_int8(bad)
    with pytest.raises(ValueError, match="float32"):
        quantize_int8(np.array([[1e300]], dtype=np.float64))


def test_dequantize_validation():
    codes = np.zeros((2, 3), dtype=np.int8)
    scales = np.ones(2, dtype=np.float32)
    with pytest.raises(ValueError, match="2-D"):
        dequantize_int8(codes[0], scales)
    with pytest.raises(TypeError, match="int8"):
        dequantize_int8(codes.astype(np.float32), scales)
    with pytest.raises(ValueError, match="scales"):
        dequantize_int8(codes, scales[:1])
    with pytest.raises(ValueError, match="scales"):
        dequantize_int8(codes, np.array([1.0, 0.0], dtype=np.float32))
    with pytest.raises(TypeError, match="scales"):
        dequantize_int8(codes, np.ones(2, dtype=np.int32))
    with pytest.raises(ValueError, match="scales"):
        dequantize_int8(codes, np.array([1.0, np.inf], dtype=np.float32))
    with pytest.raises(ValueError, match="float32"):
        dequantize_int8(codes, np.array([1.0, 1e300], dtype=np.float64))


def test_quantize_params_report_and_float_only_arrays():
    config = ModelConfig(
        vocab_size=16, dim=8, n_layers=2, n_heads=2, max_seq_len=12, mlp_dim=16
    )
    params = init_params(config, seed=1)
    quantized, report = quantize_params(params)
    assert set(quantized) == set(params)
    for name in ("tok_emb", "pos_emb", "lm_head", "ln_f_g", "layers.0.b_qkv"):
        assert np.array_equal(quantized[name], params[name])
    assert not np.array_equal(quantized["layers.0.w_qkv"], params["layers.0.w_qkv"])
    quantized_names = [
        name for name, value in params.items() if value.ndim == 2 and name not in
        ("tok_emb", "pos_emb", "lm_head")
    ]
    assert report.quantized_tensors == len(quantized_names)
    assert report.original_bytes == sum(v.nbytes for v in params.values())
    expected_quantized = report.original_bytes
    for name in quantized_names:
        rows, cols = params[name].shape
        expected_quantized -= rows * cols * 4
        expected_quantized += rows * cols + rows * 4
    assert report.quantized_bytes == expected_quantized
    assert report.compression_ratio == pytest.approx(
        report.original_bytes / report.quantized_bytes
    )
    assert report.compression_ratio > 1.5


def test_quantized_model_logits_and_nll_stay_close():
    config = ModelConfig(
        vocab_size=16, dim=8, n_layers=2, n_heads=2, max_seq_len=12, mlp_dim=16
    )
    params = init_params(config, seed=1)
    quantized, _ = quantize_params(params)
    ids = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)
    base = forward(params, config, ids)
    quant = forward(quantized, config, ids)
    assert np.allclose(base, quant, atol=0.02)
    nll_float = sequence_nll(params, config, ids)
    nll_int8 = sequence_nll(quantized, config, ids)
    assert abs(nll_int8 - nll_float) < 0.01


def test_quantize_params_validation():
    with pytest.raises(TypeError, match="mapping"):
        quantize_params(np.zeros((2, 2)))
