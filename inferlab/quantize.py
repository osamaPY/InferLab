"""Weight-only symmetric int8 quantization simulation."""

from dataclasses import dataclass

import numpy as np

# Embeddings and the output head stay in float32; only block weights are quantized.
FLOAT_ONLY = frozenset({"tok_emb", "pos_emb", "lm_head"})


@dataclass(frozen=True)
class QuantReport:
    original_bytes: int
    quantized_bytes: int
    quantized_tensors: int

    @property
    def compression_ratio(self):
        return self.original_bytes / self.quantized_bytes


def quantize_int8(matrix):
    """Per-row symmetric int8 quantization, returning (codes, scales)."""
    x = np.asarray(matrix)
    if x.ndim != 2:
        raise ValueError("matrix must be 2-D")
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError("matrix must have a floating dtype")
    if not np.all(np.isfinite(x)):
        raise ValueError("matrix must be finite")
    with np.errstate(over="ignore"):
        x32 = x.astype(np.float32)
    if not np.all(np.isfinite(x32)):
        raise ValueError("matrix values exceed float32 range")
    max_abs = np.max(np.abs(x32), axis=1)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    codes = np.rint(x32 / scales[:, None])
    codes = np.clip(codes, -127.0, 127.0).astype(np.int8)
    return codes, scales


def dequantize_int8(codes, scales):
    """Rebuild a float32 matrix from int8 codes and per-row scales."""
    q = np.asarray(codes)
    s = np.asarray(scales)
    if q.ndim != 2:
        raise ValueError("codes must be 2-D")
    if q.dtype != np.int8:
        raise TypeError("codes must have dtype int8")
    if s.ndim != 1 or s.shape[0] != q.shape[0]:
        raise ValueError("scales must be 1-D with one entry per row")
    if not np.issubdtype(s.dtype, np.floating):
        raise TypeError("scales must have a floating dtype")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("scales must be finite and positive")
    with np.errstate(over="ignore"):
        s32 = s.astype(np.float32)
    if not np.all(np.isfinite(s32)) or np.any(s32 <= 0):
        raise ValueError("scales must fit in float32 and be positive")
    return (q.astype(np.float32) * s32[:, None]).astype(np.float32)


def quantize_params(params):
    """Quantize 2-D block weights and return (dequantized params, report).

    The returned parameter dict is float32 and can be passed to ``forward``.
    Only the reported storage bytes reflect the int8 codes and scales.
    """
    if not hasattr(params, "items"):
        raise TypeError("params must be a mapping of arrays")
    out = {}
    original_bytes = 0
    quantized_bytes = 0
    quantized_tensors = 0
    for name, value in params.items():
        arr = np.asarray(value)
        if arr.ndim == 2 and name not in FLOAT_ONLY:
            codes, scales = quantize_int8(arr)
            out[name] = dequantize_int8(codes, scales)
            original_bytes += arr.nbytes
            quantized_bytes += codes.nbytes + scales.nbytes
            quantized_tensors += 1
        else:
            out[name] = np.array(arr, copy=True)
            original_bytes += arr.nbytes
            quantized_bytes += arr.nbytes
    report = QuantReport(
        original_bytes=int(original_bytes),
        quantized_bytes=int(quantized_bytes),
        quantized_tensors=quantized_tensors,
    )
    return out, report
