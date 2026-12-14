# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @seofernando25
- Branch of the public fork that holds the final code: sub/opt-inkling
- Writeup: https://huggingface.co/spaces/seofer/halo-stcquant-writeup

## What changed and why

We added `halo/data/preprocessed/fast_text.py` and wired opt-in fast-path dispatch in `halo/data/sources/loading.py`, `halo/data/preprocessed/tokenization.py`, `halo/data/preprocessed/preparation.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, and `halo/data/pipeline/coordinated_map.py`. For string text columns on single-rank runs, it uses memory-mapped Parquet loading, probe-verified zero-copy Arrow to Rust `gigatoken` batch encoding, multi-threaded flat array assembly, and single-integer bitmask Best-Fit Decreasing (BFD) packing. This cuts CPU tokenization time sharply across model families while preserving bit-exact outputs and falling back cleanly when equivalence probes do not match.

Alongside the verified tokenization speedup, we include an opt-in STCQuant KV-cache hook in `halo/inference/kv_cache.py` (tested in `tests/cpu/inference/test_cstar_kv_cache.py`) supporting Unified Exact matched-byte `STCQuant2SymCodec.from_byte_budget` (36 B / 40 B / 48 B/vec via `HALO_KV_CACHE_BYTES_PER_VEC`), 1-pass zero-sync `encode_rotated_fast`, warp-tiled FlashDecode, and optional affine-norm-preserving key scaling via `HALO_KV_CACHE_MODE=stcquant-exact` or `stcquant`; it is disabled by default with zero effect on stock KV caching or tokenization.

## Result

- Metric: text-tokens (text-tokens)
- Baseline (b9da225f323f): 3,705,681.5
- Optimized (e82ad0cc2959): 30,735,743.7 (8.294x)
- Repeats: 3 interleaved cold repeats per side (1 discarded warm-up launch per side), 16 pinned CPUs on Modal (`halo:hopper-1.3.1`), model `thinkingmachines/Inkling-2-Small` (`885d78bfca61`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`, 100K rows).
- whole sample: baseline=3,705,681.5, value=30,735,743.7 (8.294x)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

Runs on 1 node (16 pinned CPUs, no GPU required) in ~2 minutes inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1`.

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.1, base commit `b9da225f323f6deb8153d9db6b7fc401abca8b73`)

## Limits

- Restricted to single-rank `mode="text"` string/large_string datasets with `train_on_completions_only=False`; unsupported inputs or probe mismatches fall back to stock `datasets.map`.

## Acknowledgment

- Rules read and accepted by: @seofernando25, 2026-12-13
