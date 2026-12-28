# InferLab

Live report: <https://osamapy.github.io/InferLab/>

Small NumPy transformer and timing harness for checking how inference settings
change cost. It measures prefill time (time to first token), decode latency and
throughput, peak Python allocations, and weight storage after per-row int8
quantization.

## What is in it

- `model.py`: a decoder-only transformer (RMSNorm, causal attention, GELU MLP)
  with greedy generation, an optional KV cache, and mean next-token NLL.
- `quantize.py`: symmetric per-row int8 weight quantization and a byte-size
  report. Embeddings and `lm_head` stay float32.
- `benchmark.py`: `benchmark_generate` runs greedy generation with the cache on
  or off and returns `BenchmarkResult`.
- `reports/build_report.py`: sweeps cache, batch size and int8 weights and
  writes the report page in `docs/index.html`.

## Report

The committed report compares KV cache on/off for prompt lengths 8-32, batch
sizes 1-8, and float32 vs int8 weight storage with sequence NLL. Every point is
the median of three timed runs after one warmup. Timings are CPU numbers and
change with load; the page lists the processor, logical core count, OS, Python
and NumPy version it ran on. There is no GPU path yet, and `peak_bytes` is the
NumPy/Python allocation peak, not RSS or VRAM.

```powershell
python reports/build_report.py
```

## Install

Requires Python 3.10+ and NumPy.

Install the tagged release from GitHub:

```powershell
pip install "inferlab @ git+https://github.com/osamaPY/InferLab.git@v0.2.0"
```

For development:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python examples/demo.py
```

## Example

`examples/demo.py` uses a 2-layer, `dim=32` randomly initialised model on a
prompt of 8 tokens and generates 16 tokens. Output on this laptop (timings
change with the machine):

```text
run                 ttft_ms  decode_ms/tok  tokens/s  peak_kb
cache on, batch 1      0.47         0.299      3339    123.2
cache off, batch 1     0.40         0.521      1918    223.6
cache on, batch 4      0.76         0.359     11152    442.0
int8 weights: 56.6 KB vs 126.9 KB float32 (2.24x, 8 tensors)
int8 cache on: ttft 0.42 ms, 3506 tokens/s
sequence nll: float32 4.15276, int8 4.15298
```

The model is tiny, so cache-off is only modestly slower here; the gap grows
with prompt length because cache-off recomputes the whole prefix each step.
The NLL is near `log(64)` because the weights are random, not trained.

Library example:

```python
import numpy as np
from inferlab import ModelConfig, benchmark_generate, init_params, quantize_params

config = ModelConfig(
    vocab_size=64, dim=32, n_layers=2, n_heads=4, max_seq_len=96, mlp_dim=128
)
params = init_params(config, seed=0)
prompt = np.array([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=np.int64)

cached = benchmark_generate(params, config, prompt, steps=16, use_cache=True)
print(cached.ttft_ms, cached.tokens_per_second, cached.peak_bytes)

qparams, report = quantize_params(params)
print(report.original_bytes, report.quantized_bytes, report.compression_ratio)
```

## Method notes

- `forward` takes a `(batch, tokens)` integer array and returns logits of shape
  `(batch, tokens, vocab_size)`. `new_cache` allocates a `KVCache`, and passing
  it to `forward` appends keys and values at `cache.length` in place.
- `generate` picks the argmax token at each step. Cached and uncached calls
  return the same tokens.
- `benchmark_generate` requires `steps >= 2`. `ttft_ms` covers the prompt
  prefill and first token; `decode_ms_per_token` is the mean wall time for the
  remaining `steps - 1` steps; `tokens_per_second` is
  `(steps - 1) * batch_size / decode_seconds`, counting all sequences in the
  batch. `peak_bytes` is the `tracemalloc` peak from a separate untimed run,
  so it measures Python/NumPy allocations, not process RSS or GPU memory.
- `quantize_int8` scales each row by `max(abs(row)) / 127`, rounds to int8 and
  clips to `[-127, 127]`; a zero row gets scale `1.0` and all-zero codes.
  `quantize_params` returns a float32 dict with dequantized weights so it can
  run through `forward` directly. The returned frames are still float32, so the
  int8 benchmark timing measures quality and control flow, not an int8 kernel.
- `sequence_nll` averages next-token negative log-likelihood over positions
  `1..tokens-1` in float64.

## Tests

```powershell
pytest
```

The suite checks config and input validation, causal masking, batch parity,
cached vs full-forward logits, greedy generation parity, manual cross-entropy,
int8 rounding bounds, quantization report byte counts, logit/NLL drift after
quantization, benchmark output relations, argument validation, report chart
and sweep output, and the structure of the committed report page.

## Limitations

- The built-in model is a small randomly initialised NumPy transformer. There
  are no trained weights, no torch/transformers/llama.cpp backends and no GPU
  path yet.
- The library function times one wall-clock run after optional warmups; use
  `warmup` and compare medians of several runs for real measurements.
- The committed report records one CPU machine. Rerun `reports/build_report.py`
  to measure another machine or after changing the model.
- Quantization simulates storage savings only. Matmuls dequantize back to
  float32, and `peak_bytes` does not include interpreter or GPU memory.
- No sampling, padding masks, or batched prompts with different lengths.
