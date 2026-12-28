"""Timing harness for prefill (time to first token) and decode throughput."""

import gc
import numbers
import time
import tracemalloc
from dataclasses import dataclass

import numpy as np

from .model import (
    ModelConfig,
    _next_ids,
    _prepare_ids,
    forward,
    new_cache,
    parameter_bytes,
)


@dataclass(frozen=True)
class BenchmarkResult:
    use_cache: bool
    batch_size: int
    prompt_len: int
    steps: int
    ttft_ms: float
    decode_ms_per_token: float
    tokens_per_second: float
    total_ms: float
    weight_bytes: int
    peak_bytes: int


def _run_once(params, config, prompt, steps, use_cache):
    batch = prompt.shape[0]
    start = time.perf_counter()
    if use_cache:
        cache = new_cache(config, batch)
        logits = forward(params, config, prompt, cache)
        nxt = _next_ids(logits)
        ttft_s = time.perf_counter() - start
        decode_start = time.perf_counter()
        for _ in range(steps - 1):
            logits = forward(params, config, nxt, cache)
            nxt = _next_ids(logits)
        decode_s = time.perf_counter() - decode_start
    else:
        ids = prompt
        logits = forward(params, config, ids)
        nxt = _next_ids(logits)
        ttft_s = time.perf_counter() - start
        decode_start = time.perf_counter()
        for _ in range(steps - 1):
            ids = np.concatenate([ids, nxt], axis=1)
            logits = forward(params, config, ids)
            nxt = _next_ids(logits)
        decode_s = time.perf_counter() - decode_start
    return ttft_s, decode_s


def benchmark_generate(params, config, prompt_ids, steps, *, use_cache=True, warmup=0):
    """Measure greedy generation on a (batch, prompt) token array.

    ``steps`` is the number of tokens generated per sequence and must be >= 2.
    ``ttft_ms`` covers the prompt prefill and first token, ``decode_ms_per_token``
    is the mean wall time per subsequent step, and ``tokens_per_second`` counts
    decode tokens across the whole batch.
    """
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")
    prompt = _prepare_ids(prompt_ids, config)
    if not isinstance(steps, numbers.Integral) or isinstance(steps, bool) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    steps = int(steps)
    if not isinstance(warmup, numbers.Integral) or isinstance(warmup, bool) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if not isinstance(use_cache, bool):
        raise TypeError("use_cache must be a bool")
    if prompt.shape[1] + steps - 1 > config.max_seq_len:
        raise ValueError("prompt length + steps - 1 exceeds max_seq_len")

    for _ in range(int(warmup)):
        _run_once(params, config, prompt, steps, use_cache)

    ttft_s, decode_s = _run_once(params, config, prompt, steps, use_cache)

    # Memory is measured in a separate untimed run so tracing does not distort
    # the latency numbers.
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        gc.collect()
        tracemalloc.start()
    try:
        _run_once(params, config, prompt, steps, use_cache)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    batch = prompt.shape[0]
    decode_tokens = (steps - 1) * batch
    return BenchmarkResult(
        use_cache=use_cache,
        batch_size=batch,
        prompt_len=prompt.shape[1],
        steps=steps,
        ttft_ms=ttft_s * 1000.0,
        decode_ms_per_token=decode_s * 1000.0 / (steps - 1),
        tokens_per_second=decode_tokens / decode_s,
        total_ms=(ttft_s + decode_s) * 1000.0,
        weight_bytes=parameter_bytes(params),
        peak_bytes=int(peak_bytes),
    )
