"""Build the self-contained InferLab benchmark report.

Run from the repo root:

    python reports/build_report.py

Timings vary by machine, so the report records the hardware it ran on. The
output has no external assets and is written to ``docs/index.html``.
"""

from __future__ import annotations

import html
import itertools
import math
import os
import platform
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inferlab import (
    BenchmarkResult,
    ModelConfig,
    benchmark_generate,
    init_params,
    parameter_bytes,
    quantize_params,
    sequence_nll,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "index.html"
SEED = 0
STEPS = 16
TRIALS = 3
WARMUP = 1
PROMPT_LENGTHS = (8, 16, 24, 32)
BATCH_SIZES = (1, 2, 4, 8)
BASE_PROMPT_LEN = 8
NLL_TOKENS = 10
CHART_COLORS = ("#1f6f8b", "#d17a22")
CACHE_COLORS = CHART_COLORS
BATCH_COLORS = CHART_COLORS[:1]
CONFIG = ModelConfig(
    vocab_size=64,
    dim=32,
    n_layers=2,
    n_heads=4,
    max_seq_len=96,
    mlp_dim=128,
)


@dataclass(frozen=True)
class CachePoint:
    prompt_len: int
    cache_on: BenchmarkResult
    cache_off: BenchmarkResult


@dataclass(frozen=True)
class QuantResult:
    original_bytes: int
    quantized_bytes: int
    compression_ratio: float
    quantized_tensors: int
    nll_float32: float
    nll_int8: float


def _prompt(config, length, batch=1):
    tokens = np.arange(length, dtype=np.int64) % config.vocab_size
    return np.tile(tokens, (batch, 1))


def _median_result(runs):
    first = runs[0]
    return BenchmarkResult(
        use_cache=first.use_cache,
        batch_size=first.batch_size,
        prompt_len=first.prompt_len,
        steps=first.steps,
        ttft_ms=statistics.median(run.ttft_ms for run in runs),
        decode_ms_per_token=statistics.median(
            run.decode_ms_per_token for run in runs
        ),
        tokens_per_second=statistics.median(
            run.tokens_per_second for run in runs
        ),
        total_ms=statistics.median(run.total_ms for run in runs),
        weight_bytes=first.weight_bytes,
        peak_bytes=int(statistics.median(run.peak_bytes for run in runs)),
    )


def measure(params, config, prompt, *, use_cache):
    """Run ``benchmark_generate`` ``TRIALS`` times and take median fields."""
    runs = [
        benchmark_generate(
            params,
            config,
            prompt,
            steps=STEPS,
            use_cache=use_cache,
            warmup=WARMUP,
        )
        for _ in range(TRIALS)
    ]
    return _median_result(runs)


def run_cache_sweep(params, config):
    points = []
    for length in PROMPT_LENGTHS:
        prompt = _prompt(config, length)
        points.append(
            CachePoint(
                prompt_len=length,
                cache_on=measure(params, config, prompt, use_cache=True),
                cache_off=measure(params, config, prompt, use_cache=False),
            )
        )
    return points


def run_batch_sweep(params, config):
    return [
        measure(
            params,
            config,
            _prompt(config, BASE_PROMPT_LEN, batch),
            use_cache=True,
        )
        for batch in BATCH_SIZES
    ]


def run_quantization(params, config):
    quantized, report = quantize_params(params)
    tokens = _prompt(config, NLL_TOKENS)
    return QuantResult(
        original_bytes=report.original_bytes,
        quantized_bytes=report.quantized_bytes,
        compression_ratio=report.compression_ratio,
        quantized_tensors=report.quantized_tensors,
        nll_float32=sequence_nll(params, config, tokens),
        nll_int8=sequence_nll(quantized, config, tokens),
    )


def hardware_info():
    return {
        "processor": platform.processor() or "unknown",
        "logical cores": str(os.cpu_count() or "unknown"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def _line_chart(xs, series, colors, *, aria_label):
    xs = [float(value) for value in xs]
    if len(xs) < 2:
        raise ValueError("chart needs at least two x values")
    if not all(math.isfinite(value) for value in xs):
        raise ValueError("chart x values must be finite")
    if any(right <= left for left, right in itertools.pairwise(xs)):
        raise ValueError("chart x values must be strictly increasing")
    if not series:
        raise ValueError("chart needs at least one series")
    if len(series) != len(colors):
        raise ValueError("every chart series needs a color")
    for _, values in series:
        if len(values) != len(xs):
            raise ValueError("chart series must match the x values")
    values = [float(value) for _, run in series for value in run]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("chart data must be finite")

    width, height = 760, 320
    left, right, top, bottom = 64, 18, 16, 38
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_min, x_max = xs[0], xs[-1]
    y_min, y_max = min(values), max(values)
    y_pad = (
        (y_max - y_min) * 0.08
        if y_max != y_min
        else max(abs(y_max) * 0.05, 1.0)
    )
    y_min -= y_pad
    y_max += y_pad

    def x_coord(value):
        return left + plot_width * (value - x_min) / (x_max - x_min)

    def y_coord(value):
        return top + plot_height * (1.0 - (value - y_min) / (y_max - y_min))

    labels = ", ".join(name for name, _ in series)
    parts = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{html.escape(aria_label)}: {html.escape(labels)}">'
        )
    ]
    for tick in range(5):
        value = y_min + (y_max - y_min) * tick / 4
        y = y_coord(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
            f'y2="{y:.1f}" stroke="#e4e4e4" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{value:.0f}</text>'
        )
    for value in xs:
        x = x_coord(value)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top + plot_height}" x2="{x:.1f}" '
            f'y2="{top + plot_height + 4}" stroke="#888888" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 16}" text-anchor="middle" '
            f'class="axis-label">{value:g}</text>'
        )
    for (_, run), color in zip(series, colors, strict=True):
        points = " ".join(
            f"{x_coord(x):.1f},{y_coord(float(value)):.1f}"
            for x, value in zip(xs, run, strict=True)
        )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{points}"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _legend(series, colors):
    items = "".join(
        f'<li><span class="swatch" style="background:{color}"></span>'
        f"{html.escape(name)}</li>"
        for (name, _), color in zip(series, colors, strict=True)
    )
    return f'<ul class="legend">{items}</ul>'


def _table(headers, rows, *, row_headers=False):
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            if row_headers and index == 0:
                cells.append(
                    f'<th scope="row">{html.escape(str(cell))}</th>'
                )
            else:
                cells.append(f"<td>{html.escape(str(cell))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr>{head}</tr></thead>"
        "<tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _setup_table(config, params):
    settings = (
        (
            "model",
            (
                f"{config.n_layers} layers, dim {config.dim}, "
                f"{config.n_heads} heads, mlp_dim {config.mlp_dim}, "
                f"vocab_size {config.vocab_size}, "
                f"max_seq_len {config.max_seq_len}"
            ),
        ),
        ("parameters", str(sum(param.size for param in params.values()))),
        ("float32 weight bytes", str(parameter_bytes(params))),
        ("seed", str(SEED)),
        (
            "prompt ids",
            "0..length-1 wrapped modulo vocab_size",
        ),
        (
            "timing",
            (
                f"median of {TRIALS} runs after {WARMUP} warmup, "
                f"{STEPS} generated tokens per run"
            ),
        ),
    )
    return _table(("setting", "value"), settings, row_headers=True)


def _cache_table(points):
    rows = []
    for point in points:
        rows.append(
            (
                point.prompt_len,
                f"{point.cache_on.ttft_ms:.2f}",
                f"{point.cache_on.decode_ms_per_token:.3f}",
                f"{point.cache_on.tokens_per_second:.0f}",
                f"{point.cache_off.ttft_ms:.2f}",
                f"{point.cache_off.decode_ms_per_token:.3f}",
                f"{point.cache_off.tokens_per_second:.0f}",
            )
        )
    return _table(
        (
            "prompt tokens",
            "cache on ttft ms",
            "cache on decode ms/tok",
            "cache on tokens/s",
            "cache off ttft ms",
            "cache off decode ms/tok",
            "cache off tokens/s",
        ),
        rows,
    )


def _batch_table(results):
    rows = [
        (
            result.batch_size,
            f"{result.ttft_ms:.2f}",
            f"{result.decode_ms_per_token:.3f}",
            f"{result.tokens_per_second:.0f}",
            f"{result.peak_bytes / 1024:.1f}",
        )
        for result in results
    ]
    return _table(
        ("batch", "ttft ms", "decode ms/tok", "tokens/s", "peak KB"),
        rows,
    )


def _quant_table(result):
    rows = (
        ("float32 weight bytes", str(result.original_bytes)),
        ("int8 weight bytes", str(result.quantized_bytes)),
        ("compression ratio", f"{result.compression_ratio:.2f}x"),
        ("quantized tensors", str(result.quantized_tensors)),
        ("sequence nll float32", f"{result.nll_float32:.5f}"),
        ("sequence nll int8", f"{result.nll_int8:.5f}"),
        ("nll difference", f"{result.nll_int8 - result.nll_float32:+.5f}"),
    )
    return _table(("metric", "value"), rows, row_headers=True)


def _hardware_table(info):
    rows = [(name, value) for name, value in info.items()]
    return _table(("item", "value"), rows, row_headers=True)


CSS = """
:root {
  color-scheme: light;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: #ffffff;
  color: #111111;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5;
}
main { max-width: 860px; margin: 0 auto; padding: 32px 20px 56px; }
h1 { margin: 0 0 12px; font-size: 26px; line-height: 1.25; }
h2 { margin: 32px 0 8px; font-size: 19px; }
p { max-width: 76ch; }
.caption { color: #555555; font-size: 13px; }
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em;
}
.table-wrap { overflow-x: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td {
  padding: 6px 8px;
  border-bottom: 1px solid #d0d0d0;
  text-align: right;
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; }
thead th { font-weight: 600; }
tbody th { font-weight: 600; }
.chart { overflow-x: auto; margin: 14px 0 6px; }
.chart svg { display: block; width: 100%; min-width: 620px; height: auto; }
.axis-label { fill: #555555; font-size: 11px; font-family: inherit; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 16px; margin: 6px 0 0; padding: 0; list-style: none; font-size: 13px; }
.swatch { display: inline-block; width: 10px; height: 10px; margin-right: 6px; }
footer { margin-top: 36px; padding-top: 12px; border-top: 1px solid #d0d0d0; font-size: 13px; }
@media (max-width: 560px) {
  main { padding-top: 20px; }
  h1 { font-size: 22px; }
}
"""


def build_report(output_path):
    output_path = Path(output_path)
    config = CONFIG
    params = init_params(config, seed=SEED)
    cache_points = run_cache_sweep(params, config)
    batch_results = run_batch_sweep(params, config)
    quant = run_quantization(params, config)
    hardware = hardware_info()

    cache_series = [
        ("cache on", tuple(p.cache_on.tokens_per_second for p in cache_points)),
        ("cache off", tuple(p.cache_off.tokens_per_second for p in cache_points)),
    ]
    cache_chart = _line_chart(
        [p.prompt_len for p in cache_points],
        cache_series,
        CACHE_COLORS,
        aria_label="decode tokens per second by prompt length",
    )
    batch_series = [
        (
            "cache on",
            tuple(r.tokens_per_second for r in batch_results),
        )
    ]
    batch_chart = _line_chart(
        [r.batch_size for r in batch_results],
        batch_series,
        BATCH_COLORS,
        aria_label="decode tokens per second by batch size",
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>InferLab inference report</title>
<style>{CSS}</style>
</head>
<body>
<main>
<header>
<h1>Transformer inference timings on CPU</h1>
<p>Timings for the small NumPy transformer in InferLab: KV cache on and off
across prompt lengths, batch-size scaling, and int8 weight storage. The model
has random untrained weights, so the numbers describe runtime cost and
quantization error, not output quality.</p>
</header>

<section>
<h2>Setup</h2>
<p>Prompts are deterministic token ids and every point is the median of
{TRIALS} runs after {WARMUP} warmup. Time to first token (TTFT) covers the
prompt prefill and the first generated token; decode time covers the remaining
{STEPS - 1} steps.</p>
{_setup_table(config, params)}
</section>

<section>
<h2>KV cache and prompt length</h2>
{_cache_table(cache_points)}
<div class="chart">
{cache_chart}
</div>
{_legend(cache_series, CACHE_COLORS)}
<p class="caption">Decode throughput against prompt length, batch size 1
(higher is better).</p>
<p>With the cache on, each step runs only the new token and reuses earlier
keys and values, so throughput stays roughly flat as the prompt grows. With
the cache off, each step reruns the full prefix, so the gap widens with prompt
length.</p>
</section>

<section>
<h2>Batch size</h2>
{_batch_table(batch_results)}
<div class="chart">
{batch_chart}
</div>
{_legend(batch_series, BATCH_COLORS)}
<p class="caption">Decode throughput against batch size with an
{BASE_PROMPT_LEN}-token prompt and cache on (higher is better).</p>
<p>Decode ms/token is wall time for one step across the whole batch, and
tokens/s counts every sequence in the batch. The same model runs on each
sequence, so larger batches raise total throughput while step latency also
rises.</p>
</section>

<section>
<h2>int8 weight quantization</h2>
{_quant_table(quant)}
<p>Only 2-D block weights are quantized per row to symmetric int8; token and
position embeddings and <code>lm_head</code> stay float32. The quantized model
dequantizes weights back to float32 before each matmul, so the smaller
storage is real but the timing is not an int8 kernel. The NLL line is the
mean next-token loss on a fixed {NLL_TOKENS}-token sequence and measures the
loss change from quantization on this toy model; with random weights the
change is tiny and can have either sign.</p>
</section>

<section>
<h2>Hardware and setup</h2>
{_hardware_table(hardware)}
<p>CPU-only run: this project has no GPU, torch or llama.cpp backend yet.
<code>peak_bytes</code> in the batch table is the tracemalloc peak of Python
and NumPy allocations during one generation, not process RSS or GPU/VRAM
memory. Timings were taken on the machine listed above and change with CPU,
NumPy build and load.</p>
</section>

<section>
<h2>Limitations</h2>
<p>Small random-weight model and vocabulary, one CPU machine, {TRIALS} timed
runs per point. No sampling, padding, GPU kernels or external backends. See
the README for the benchmark API and its scope.</p>
</section>

<footer>
<p>Generated by <code>reports/build_report.py</code> with seed {SEED}; no
external assets.</p>
</footer>
</main>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(document)


if __name__ == "__main__":
    build_report(DEFAULT_OUTPUT)
    print(f"wrote {DEFAULT_OUTPUT}")
