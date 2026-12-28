"""Small decoder-only transformer for local inference benchmarks."""

import numbers
from dataclasses import dataclass

import numpy as np


def _positive_int(name, value):
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    max_seq_len: int
    mlp_dim: int
    eps: float = 1e-5

    def __post_init__(self):
        for name in ("vocab_size", "dim", "n_layers", "n_heads", "max_seq_len", "mlp_dim"):
            object.__setattr__(self, name, _positive_int(name, getattr(self, name)))
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if not isinstance(self.eps, numbers.Real) or isinstance(self.eps, bool):
            raise TypeError("eps must be a number")
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be a positive number")
        object.__setattr__(self, "eps", float(self.eps))


def param_shapes(config):
    """Expected parameter name -> shape for a config."""
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")
    shapes = {
        "tok_emb": (config.vocab_size, config.dim),
        "pos_emb": (config.max_seq_len, config.dim),
        "ln_f_g": (config.dim,),
        "lm_head": (config.dim, config.vocab_size),
    }
    for i in range(config.n_layers):
        prefix = f"layers.{i}."
        shapes[prefix + "ln1_g"] = (config.dim,)
        shapes[prefix + "w_qkv"] = (config.dim, 3 * config.dim)
        shapes[prefix + "b_qkv"] = (3 * config.dim,)
        shapes[prefix + "w_o"] = (config.dim, config.dim)
        shapes[prefix + "b_o"] = (config.dim,)
        shapes[prefix + "ln2_g"] = (config.dim,)
        shapes[prefix + "w_up"] = (config.dim, config.mlp_dim)
        shapes[prefix + "b_up"] = (config.mlp_dim,)
        shapes[prefix + "w_down"] = (config.mlp_dim, config.dim)
        shapes[prefix + "b_down"] = (config.dim,)
    return shapes


def init_params(config, seed=0):
    """Randomly initialise parameters (float32). Weights are normal(0, 0.02)."""
    if not isinstance(seed, numbers.Integral) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    rng = np.random.default_rng(int(seed))
    params = {}
    for name, shape in param_shapes(config).items():
        if name.endswith("_emb") or name == "lm_head":
            params[name] = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif name.endswith("_g"):
            params[name] = np.ones(shape, dtype=np.float32)
        elif name.startswith("b_") or ".b_" in name:
            params[name] = np.zeros(shape, dtype=np.float32)
        else:
            params[name] = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
    return params


@dataclass
class KVCache:
    keys: list[np.ndarray]
    values: list[np.ndarray]
    length: int = 0


def new_cache(config, batch_size):
    """Allocate an empty key/value cache for ``batch_size`` sequences."""
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")
    batch_size = _positive_int("batch_size", batch_size)
    head_dim = config.dim // config.n_heads
    shape = (batch_size, config.n_heads, config.max_seq_len, head_dim)
    keys = [np.zeros(shape, dtype=np.float32) for _ in range(config.n_layers)]
    values = [np.zeros(shape, dtype=np.float32) for _ in range(config.n_layers)]
    return KVCache(keys=keys, values=values)


def parameter_bytes(params):
    """Total array storage of a parameter dict in bytes."""
    if not hasattr(params, "values"):
        raise TypeError("params must be a mapping of arrays")
    return int(sum(np.asarray(value).nbytes for value in params.values()))


def _rmsnorm(x, gain, eps):
    scale = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * scale * gain


def _gelu(x):
    # tanh approximation used by GPT-2
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def _softmax(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _prepare_ids(input_ids, config):
    ids = np.asarray(input_ids)
    if not np.issubdtype(ids.dtype, np.integer):
        raise TypeError("input_ids must have an integer dtype")
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch, tokens) with tokens >= 1")
    if ids.min() < 0 or ids.max() >= config.vocab_size:
        raise ValueError("input_ids must be in [0, vocab_size)")
    return ids


def _next_ids(logits):
    return np.argmax(logits[:, -1, :], axis=-1)[:, None].astype(np.int64)


def forward(params, config, input_ids, cache=None):
    """Run the model on ``input_ids`` of shape (batch, tokens) and return logits.

    With a ``cache`` from ``new_cache`` new keys/values are appended at
    ``cache.length`` and the cache is updated in place.
    """
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")
    ids = _prepare_ids(input_ids, config)
    batch, tokens = ids.shape
    if cache is not None:
        if not isinstance(cache, KVCache):
            raise TypeError("cache must be a KVCache")
        pos = cache.length
        if not isinstance(pos, numbers.Integral) or isinstance(pos, bool) or pos < 0:
            raise ValueError("cache length must be a non-negative integer")
        expected = (batch, config.n_heads, config.max_seq_len, config.dim // config.n_heads)
        if len(cache.keys) != config.n_layers or len(cache.values) != config.n_layers:
            raise ValueError("cache layer count does not match config")
        if any(k.shape != expected for k in cache.keys) or any(v.shape != expected for v in cache.values):
            raise ValueError("cache shape does not match config or batch size")
    else:
        pos = 0
    if pos + tokens > config.max_seq_len:
        raise ValueError("sequence length exceeds max_seq_len")

    x = params["tok_emb"][ids] + params["pos_emb"][pos : pos + tokens]
    head_dim = config.dim // config.n_heads
    new_keys = []
    new_values = []
    for i in range(config.n_layers):
        prefix = f"layers.{i}."
        h = _rmsnorm(x, params[prefix + "ln1_g"], config.eps)
        qkv = h @ params[prefix + "w_qkv"] + params[prefix + "b_qkv"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(batch, tokens, config.n_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, tokens, config.n_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, tokens, config.n_heads, head_dim).transpose(0, 2, 1, 3)

        if cache is not None and pos > 0:
            k_all = np.concatenate([cache.keys[i][:, :, :pos], k], axis=2)
            v_all = np.concatenate([cache.values[i][:, :, :pos], v], axis=2)
        else:
            k_all, v_all = k, v
        new_keys.append(k)
        new_values.append(v)

        scores = (q @ k_all.swapaxes(-1, -2)) / np.sqrt(head_dim)
        if tokens > 1:
            q_pos = np.arange(pos, pos + tokens)
            k_pos = np.arange(pos + tokens)
            mask = k_pos[None, :] <= q_pos[:, None]
            scores = np.where(mask, scores, -np.inf)
        weights = _softmax(scores, axis=-1)
        attn = (weights @ v_all).transpose(0, 2, 1, 3).reshape(batch, tokens, config.dim)
        x = x + attn @ params[prefix + "w_o"] + params[prefix + "b_o"]

        h2 = _rmsnorm(x, params[prefix + "ln2_g"], config.eps)
        up = _gelu(h2 @ params[prefix + "w_up"] + params[prefix + "b_up"])
        x = x + up @ params[prefix + "w_down"] + params[prefix + "b_down"]

    if cache is not None:
        for i in range(config.n_layers):
            cache.keys[i][:, :, pos : pos + tokens] = new_keys[i]
            cache.values[i][:, :, pos : pos + tokens] = new_values[i]
        cache.length = pos + tokens

    x = _rmsnorm(x, params["ln_f_g"], config.eps)
    return x @ params["lm_head"]


def generate(params, config, prompt_ids, steps, use_cache=True):
    """Greedy generation of ``steps`` new tokens from a (batch, prompt) array."""
    prompt = _prepare_ids(prompt_ids, config)
    if not isinstance(steps, numbers.Integral) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    steps = int(steps)
    if not isinstance(use_cache, bool):
        raise TypeError("use_cache must be a bool")
    if prompt.shape[1] + steps - 1 > config.max_seq_len:
        raise ValueError("prompt length + steps - 1 exceeds max_seq_len")

    pieces = []
    if use_cache:
        cache = new_cache(config, prompt.shape[0])
        logits = forward(params, config, prompt, cache)
        nxt = _next_ids(logits)
        pieces.append(nxt)
        for _ in range(steps - 1):
            logits = forward(params, config, nxt, cache)
            nxt = _next_ids(logits)
            pieces.append(nxt)
    else:
        ids = prompt
        for step in range(steps):
            logits = forward(params, config, ids)
            nxt = _next_ids(logits)
            pieces.append(nxt)
            if step + 1 < steps:
                ids = np.concatenate([ids, nxt], axis=1)
    return np.concatenate(pieces, axis=1)


def sequence_nll(params, config, token_ids):
    """Mean next-token negative log-likelihood over a (batch, tokens) sequence."""
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")
    ids = _prepare_ids(token_ids, config)
    if ids.shape[1] < 2:
        raise ValueError("need at least 2 tokens to score a sequence")
    if ids.shape[1] > config.max_seq_len:
        raise ValueError("sequence length exceeds max_seq_len")
    logits = forward(params, config, ids)[:, :-1, :].astype(np.float64)
    m = np.max(logits, axis=-1, keepdims=True)
    log_probs = logits - m - np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True))
    targets = ids[:, 1:][..., None]
    target_log_probs = np.take_along_axis(log_probs, targets, axis=-1)[..., 0]
    return float(-np.mean(target_log_probs))
