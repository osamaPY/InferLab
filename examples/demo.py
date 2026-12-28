import numpy as np

from inferlab import (
    ModelConfig,
    benchmark_generate,
    init_params,
    quantize_params,
    sequence_nll,
)


def main():
    config = ModelConfig(
        vocab_size=64, dim=32, n_layers=2, n_heads=4, max_seq_len=96, mlp_dim=128
    )
    params = init_params(config, seed=0)
    prompt = np.array([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=np.int64)
    batched = np.repeat(prompt, 4, axis=0)

    runs = [
        ("cache on, batch 1", params, prompt, True),
        ("cache off, batch 1", params, prompt, False),
        ("cache on, batch 4", params, batched, True),
    ]
    print("run                 ttft_ms  decode_ms/tok  tokens/s  peak_kb")
    for label, run_params, run_prompt, use_cache in runs:
        result = benchmark_generate(
            run_params, config, run_prompt, steps=16, use_cache=use_cache, warmup=1
        )
        print(
            f"{label:<19} {result.ttft_ms:7.2f}  {result.decode_ms_per_token:12.3f}"
            f"  {result.tokens_per_second:8.0f}  {result.peak_bytes / 1024:7.1f}"
        )

    quantized, report = quantize_params(params)
    result = benchmark_generate(quantized, config, prompt, steps=16, use_cache=True, warmup=1)
    print(
        f"int8 weights: {report.quantized_bytes / 1024:.1f} KB vs "
        f"{report.original_bytes / 1024:.1f} KB float32 "
        f"({report.compression_ratio:.2f}x, {report.quantized_tensors} tensors)"
    )
    print(
        f"int8 cache on: ttft {result.ttft_ms:.2f} ms, "
        f"{result.tokens_per_second:.0f} tokens/s"
    )

    tokens = np.array([[1, 5, 9, 13, 17, 21, 25, 29, 33, 37]], dtype=np.int64)
    nll_float = sequence_nll(params, config, tokens)
    nll_quant = sequence_nll(quantized, config, tokens)
    print(f"sequence nll: float32 {nll_float:.5f}, int8 {nll_quant:.5f}")


if __name__ == "__main__":
    main()
