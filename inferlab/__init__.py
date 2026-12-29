"""Inference benchmark helpers for a small NumPy transformer."""

from .benchmark import BenchmarkResult, benchmark_generate
from .model import (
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
from .quantize import (
    QuantReport,
    dequantize_int8,
    quantize_int8,
    quantize_params,
)

__version__ = "0.2.1"

__all__ = [
    "BenchmarkResult",
    "KVCache",
    "ModelConfig",
    "QuantReport",
    "__version__",
    "benchmark_generate",
    "dequantize_int8",
    "forward",
    "generate",
    "init_params",
    "new_cache",
    "param_shapes",
    "parameter_bytes",
    "quantize_int8",
    "quantize_params",
    "sequence_nll",
]
