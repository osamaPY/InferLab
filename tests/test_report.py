import math
import platform
import re
from pathlib import Path

import pytest

from inferlab import ModelConfig, init_params
from reports.build_report import (
    BATCH_SIZES,
    CHART_COLORS,
    PROMPT_LENGTHS,
    STEPS,
    _line_chart,
    build_report,
    run_batch_sweep,
    run_cache_sweep,
    run_quantization,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def generated_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "index.html"
    build_report(path)
    return path.read_text(encoding="utf-8")


def test_line_chart_validation():
    with pytest.raises(ValueError, match="two x values"):
        _line_chart([1], [("a", [1.0])], CHART_COLORS[:1], aria_label="speed")
    with pytest.raises(ValueError, match="finite"):
        _line_chart([1, float("nan")], [("a", [1.0, 2.0])], CHART_COLORS[:1], aria_label="speed")
    with pytest.raises(ValueError, match="strictly increasing"):
        _line_chart([2, 2], [("a", [1.0, 2.0])], CHART_COLORS[:1], aria_label="speed")
    with pytest.raises(ValueError, match="at least one series"):
        _line_chart([1, 2], [], (), aria_label="speed")
    with pytest.raises(ValueError, match="color"):
        _line_chart([1, 2], [("a", [1.0, 2.0])], (), aria_label="speed")
    with pytest.raises(ValueError, match="match the x values"):
        _line_chart([1, 2, 3], [("a", [1.0, 2.0])], CHART_COLORS[:1], aria_label="speed")
    with pytest.raises(ValueError, match="finite"):
        _line_chart([1, 2], [("a", [1.0, float("inf")])], CHART_COLORS[:1], aria_label="speed")


def test_sweeps_record_expected_points():
    config = ModelConfig(
        vocab_size=16,
        dim=8,
        n_layers=1,
        n_heads=2,
        max_seq_len=48,
        mlp_dim=16,
    )
    params = init_params(config, seed=0)

    cache_points = run_cache_sweep(params, config)
    assert [point.prompt_len for point in cache_points] == list(PROMPT_LENGTHS)
    for point in cache_points:
        for result in (point.cache_on, point.cache_off):
            assert result.batch_size == 1
            assert result.prompt_len == point.prompt_len
            assert result.steps == STEPS
            assert math.isfinite(result.ttft_ms) and result.ttft_ms > 0
            assert math.isfinite(result.decode_ms_per_token)
            assert result.decode_ms_per_token > 0
            assert math.isfinite(result.tokens_per_second)
            assert result.tokens_per_second > 0
            assert result.peak_bytes > 0

    batch_results = run_batch_sweep(params, config)
    assert [result.batch_size for result in batch_results] == list(BATCH_SIZES)
    for result in batch_results:
        assert result.prompt_len == 8
        assert result.tokens_per_second > 0

    quant = run_quantization(params, config)
    assert quant.original_bytes > quant.quantized_bytes > 0
    assert quant.compression_ratio == pytest.approx(
        quant.original_bytes / quant.quantized_bytes
    )
    assert quant.quantized_tensors > 0
    assert math.isfinite(quant.nll_float32)
    assert math.isfinite(quant.nll_int8)


def test_quantization_is_deterministic():
    config = ModelConfig(
        vocab_size=16,
        dim=8,
        n_layers=1,
        n_heads=2,
        max_seq_len=48,
        mlp_dim=16,
    )
    params = init_params(config, seed=0)
    first = run_quantization(params, config)
    second = run_quantization(params, config)
    assert first == second


def test_build_report_writes_self_contained_report(generated_report):
    assert generated_report.startswith("<!doctype html>")
    assert "Transformer inference timings on CPU" in generated_report
    assert generated_report.count("<svg ") == 2
    assert generated_report.count("<polyline ") == 3
    for heading in (
        "KV cache and prompt length",
        "Batch size",
        "int8 weight quantization",
        "Hardware and setup",
        "Limitations",
    ):
        assert heading in generated_report
    for header in (
        "cache on tokens/s",
        "cache off tokens/s",
        "sequence nll float32",
        "logical cores",
    ):
        assert header in generated_report
    assert platform.python_version() in generated_report
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in generated_report
    assert (
        re.search(r"\b(?:nan|inf|infinity)\b", generated_report, re.IGNORECASE)
        is None
    )


def test_committed_report_matches_structure(generated_report):
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")

    assert committed.startswith("<!doctype html>")
    assert "Transformer inference timings on CPU" in committed
    assert committed.count("<svg ") == 2
    assert committed.count("<polyline ") == 3
    for heading in (
        "KV cache and prompt length",
        "Batch size",
        "int8 weight quantization",
        "Hardware and setup",
    ):
        assert heading in committed
    assert "Hardware and setup" in generated_report
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in committed
    assert (
        re.search(r"\b(?:nan|inf|infinity)\b", committed, re.IGNORECASE)
        is None
    )
