"""Unit tests for Halo's opt-in STCQuant KV-cache hook (2-Sym FlashDecode, Turbo 35 B/vec, affine norm scale)."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from halo.inference.kv_cache import (
    CStarKVCache,
    CStarKVCacheConfig,
    build_rollout_kv_cache,
    resolve_kv_cache_config_from_env,
)


def test_kv_cache_disabled_by_default(monkeypatch):
    monkeypatch.delenv("HALO_KV_CACHE_MODE", raising=False)
    assert resolve_kv_cache_config_from_env() is None
    assert build_rollout_kv_cache(SimpleNamespace(num_hidden_layers=4), device="cpu") is None


def test_kv_cache_invalid_mode_rejected(monkeypatch):
    monkeypatch.setenv("HALO_KV_CACHE_MODE", "typo_mode")
    with pytest.raises(ValueError, match="HALO_KV_CACHE_MODE"):
        resolve_kv_cache_config_from_env()


def test_kv_cache_turbo_invalid_states_rejected():
    with pytest.raises(ValueError, match="STCQuantTurboCodec"):
        CStarKVCacheConfig(mode="stcquant-turbo", states=256)


def test_kv_cache_config_env_parsing(monkeypatch):
    monkeypatch.setenv("HALO_KV_CACHE_MODE", "stcquant")
    monkeypatch.setenv("HALO_KV_CACHE_BITS", "3.0")
    monkeypatch.setenv("HALO_KV_CACHE_STATES", "64")
    monkeypatch.setenv("HALO_KV_CACHE_CENTER_KEYS", "1")
    monkeypatch.setenv("HALO_KV_CACHE_PRESERVE_KEY_NORM", "1")
    cfg = resolve_kv_cache_config_from_env()
    assert cfg is not None
    assert cfg.mode == "stcquant"
    assert cfg.bits_k == 3.0
    assert cfg.bits_v == 3.0
    assert cfg.states == 64
    assert cfg.nu == 6
    assert cfg.center_keys is True
    assert cfg.packed is True
    assert cfg.preserve_key_norm is True


def test_kv_cache_turbo_and_2sym_env_parsing(monkeypatch):
    monkeypatch.delenv("HALO_KV_CACHE_BITS", raising=False)
    monkeypatch.delenv("HALO_KV_CACHE_BITS_K", raising=False)
    monkeypatch.delenv("HALO_KV_CACHE_BITS_V", raising=False)
    monkeypatch.delenv("HALO_KV_CACHE_STATES", raising=False)
    monkeypatch.delenv("HALO_KV_CACHE_CODEC", raising=False)
    monkeypatch.setenv("HALO_KV_CACHE_MODE", "stcquant-turbo")
    monkeypatch.setenv("HALO_KV_CACHE_PRESERVE_KEY_NORM", "1")
    cfg_turbo = resolve_kv_cache_config_from_env()
    assert cfg_turbo is not None
    assert cfg_turbo.mode == "stcquant-turbo"
    assert cfg_turbo.states == 16
    assert cfg_turbo.nu == 4
    assert cfg_turbo.bits_k == 2.0
    assert cfg_turbo.preserve_key_norm is True

    monkeypatch.setenv("HALO_KV_CACHE_MODE", "stcquant-2sym")
    monkeypatch.setenv("HALO_KV_CACHE_PRESERVE_KEY_NORM", "0")
    cfg_2sym = resolve_kv_cache_config_from_env()
    assert cfg_2sym is not None
    assert cfg_2sym.mode == "stcquant"
    assert cfg_2sym.codec == "2sym"
    assert cfg_2sym.bits_k == 2.0
    assert cfg_2sym.states == 64
    assert cfg_2sym.preserve_key_norm is False


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_cstar_kv_cache_packed_prefill_decode_and_clone(head_dim):
    pytest.importorskip("stcquant")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = CStarKVCacheConfig(bits_k=3.0, bits_v=3.0, states=64, center_keys=True, tol_delta=0.05, packed=True)
    cache = CStarKVCache(num_layers=2, cfg=cfg, device=device)

    g = torch.Generator(device=device).manual_seed(7)
    k_pre = torch.randn((1, 4, 64, head_dim), generator=g, device=device, dtype=torch.bfloat16)
    v_pre = torch.randn((1, 4, 64, head_dim), generator=g, device=device, dtype=torch.bfloat16)
    k0, v0 = cache.update(k_pre, v_pre, layer_idx=0)
    assert k0.shape == k_pre.shape
    assert v0.shape == v_pre.shape
    assert cache.get_seq_length() == 64

    if device == "cuda":
        layer0 = cache.layers[0]
        assert layer0.q_k is None and layer0.q_v is None
        assert layer0._slots_k is not None
        assert layer0._scales_k is not None and layer0._scales_k.dtype == torch.float16
        stats = cache.compression_stats()
        assert stats["real_compression_ratio"] > 3.5, stats

    cloned = cache.clone()
    k_dec = torch.randn((1, 4, 1, head_dim), generator=g, device=device, dtype=torch.bfloat16)
    v_dec = torch.randn((1, 4, 1, head_dim), generator=g, device=device, dtype=torch.bfloat16)
    k1, v1 = cloned.update(k_dec, v_dec, layer_idx=0)
    assert k1.shape == (1, 4, 65, head_dim)
    assert v1.shape == (1, 4, 65, head_dim)
    assert cache.get_seq_length() == 64
    assert cloned.get_seq_length() == 65
    assert torch.isfinite(k1).all() and torch.isfinite(v1).all()


def test_cstar_2sym_warptiled_flashdecode_and_clone():
    pytest.importorskip("stcquant")
    if not torch.cuda.is_available():
        pytest.skip("STCQuant2SymCodec warp-tiled FlashDecode requires CUDA.")
    device = "cuda"
    cfg = CStarKVCacheConfig(
        bits_k=2.0,
        bits_v=2.0,
        states=64,
        center_keys=True,
        tol_delta=0.02,
        packed=True,
        mode="stcquant",
        codec="2sym",
    )
    cache = CStarKVCache(num_layers=1, cfg=cfg, device=device)

    g = torch.Generator(device=device).manual_seed(11)
    k_pre = torch.randn((1, 2, 64, 128), generator=g, device=device, dtype=torch.float32)
    v_pre = torch.randn((1, 2, 64, 128), generator=g, device=device, dtype=torch.float32)
    cache.update(k_pre, v_pre, layer_idx=0)

    layer0 = cache.layers[0]
    assert layer0._storage_kind_k == "2sym"
    assert layer0._storage_kind_v == "2sym"
    assert layer0._slots_k is not None and layer0._slots_k.dtype == torch.uint16
    assert layer0.q_k is None and layer0.q_v is None

    cloned = cache.clone()
    k_dec = torch.randn((1, 2, 1, 128), generator=g, device=device, dtype=torch.float32)
    v_dec = torch.randn((1, 2, 1, 128), generator=g, device=device, dtype=torch.float32)
    k_full, v_full = cloned.update(k_dec, v_dec, layer_idx=0)
    assert cloned.get_seq_length() == 65
    assert cache.get_seq_length() == 64

    q = torch.randn((1, 8, 1, 128), generator=g, device=device, dtype=torch.float32)
    o_fused = cloned.fused_gqa_decode(q, layer_idx=0)
    o_ref = F.scaled_dot_product_attention(
        q,
        k_full.repeat_interleave(4, dim=1),
        v_full.repeat_interleave(4, dim=1),
    )
    max_err = (o_fused - o_ref).abs().max().item()
    assert max_err < 1e-4, f"2-Sym warp-tiled FlashDecode mismatch: {max_err}"

    stats = cloned.compression_stats()
    assert layer0.slot_bytes_k <= 46
    assert stats["real_compression_ratio"] > 4.8, stats


@pytest.mark.parametrize("bytes_per_vec", [36, 40, 48])
def test_cstar_unified_exact_from_byte_budget(bytes_per_vec):
    pytest.importorskip("stcquant")
    if not torch.cuda.is_available():
        pytest.skip("Unified Exact 2-Sym FlashDecode requires CUDA.")
    device = "cuda"
    cfg = CStarKVCacheConfig(
        bits_k=2.0,
        bits_v=2.0,
        states=16,
        center_keys=True,
        packed=True,
        mode="stcquant",
        codec="2sym",
        bytes_per_vec=bytes_per_vec,
    )
    cache = CStarKVCache(num_layers=1, cfg=cfg, device=device)
    g = torch.Generator(device=device).manual_seed(23)
    k = torch.randn((1, 2, 32, 128), generator=g, device=device, dtype=torch.float16)
    v = torch.randn((1, 2, 32, 128), generator=g, device=device, dtype=torch.float16)
    k_full, v_full = cache.update(k, v, layer_idx=0)
    layer0 = cache.layers[0]
    assert layer0.slot_bytes_k + 2 <= bytes_per_vec
    q = torch.randn((1, 8, 1, 128), generator=g, device=device, dtype=torch.float16)
    o_fused = cache.fused_gqa_decode(q, layer_idx=0)
    o_ref = F.scaled_dot_product_attention(
        q.float(),
        k_full.float().repeat_interleave(4, dim=1),
        v_full.float().repeat_interleave(4, dim=1),
    ).to(torch.float16)
    max_err = (o_fused - o_ref).float().abs().max().item()
    assert max_err < 1e-2, f"bytes_per_vec={bytes_per_vec} FlashDecode mismatch: {max_err}"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stcquant_turbo_35b_storage_clone_and_flashdecode(device):
    pytest.importorskip("stcquant")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable.")
    cfg = CStarKVCacheConfig(
        bits_k=2.0,
        bits_v=2.0,
        states=16,
        center_keys=True,
        packed=True,
        mode="stcquant-turbo",
    )
    cache = CStarKVCache(num_layers=1, cfg=cfg, device=device)

    g = torch.Generator(device=device).manual_seed(19)
    k_pre = torch.randn((1, 2, 64, 128), generator=g, device=device, dtype=torch.float32)
    v_pre = torch.randn((1, 2, 64, 128), generator=g, device=device, dtype=torch.float32)
    cache.update(k_pre, v_pre, layer_idx=0)

    layer0 = cache.layers[0]
    assert layer0._storage_kind_k == "turbo"
    assert layer0._storage_kind_v == "turbo"
    assert layer0.slot_bytes_k == 35
    assert layer0.slot_bytes_v == 35
    assert layer0.q_k is None and layer0.q_v is None

    cloned = cache.clone()
    k_dec = torch.randn((1, 2, 1, 128), generator=g, device=device, dtype=torch.float32)
    v_dec = torch.randn((1, 2, 1, 128), generator=g, device=device, dtype=torch.float32)
    k_full, v_full = cloned.update(k_dec, v_dec, layer_idx=0)
    assert cloned.get_seq_length() == 65
    assert cache.get_seq_length() == 64

    stats = cloned.compression_stats()
    # 35 B/vec vs 256 B/vec BF16 (~7.31x ideal, >6.5x real including c_k mean tensor)
    assert stats["real_compression_ratio"] > 6.5, stats

    if device == "cuda":
        q = torch.randn((1, 8, 1, 128), generator=g, device=device, dtype=torch.float32)
        o_fused = cloned.fused_gqa_decode(q, layer_idx=0)
        o_ref = F.scaled_dot_product_attention(
            q,
            k_full.repeat_interleave(4, dim=1),
            v_full.repeat_interleave(4, dim=1),
        )
        max_err = (o_fused - o_ref).abs().max().item()
        assert max_err < 1e-4, f"Turbo FlashDecode mismatch: {max_err}"


@pytest.mark.parametrize("mode", ["stcquant", "stcquant-turbo"])
@pytest.mark.parametrize("center_keys", [True, False])
def test_affine_norm_preserving_key_scale(mode, center_keys):
    pytest.importorskip("stcquant")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_mse = CStarKVCacheConfig(
        bits_k=2.0,
        bits_v=2.0,
        states=16 if mode == "stcquant-turbo" else 64,
        center_keys=center_keys,
        packed=True,
        mode=mode,
        preserve_key_norm=False,
    )
    cfg_norm = CStarKVCacheConfig(
        bits_k=2.0,
        bits_v=2.0,
        states=16 if mode == "stcquant-turbo" else 64,
        center_keys=center_keys,
        packed=True,
        mode=mode,
        preserve_key_norm=True,
    )
    cache_mse = CStarKVCache(num_layers=1, cfg=cfg_mse, device=device)
    cache_norm = CStarKVCache(num_layers=1, cfg=cfg_norm, device=device)

    g = torch.Generator(device=device).manual_seed(23)
    # Realistic keys with a non-zero per-head DC offset so affine centering is non-trivial
    dc = torch.randn((1, 2, 1, 128), generator=g, device=device, dtype=torch.float32) * 1.5
    k_in = dc + torch.randn((1, 2, 64, 128), generator=g, device=device, dtype=torch.float32)
    v_in = torch.randn((1, 2, 64, 128), generator=g, device=device, dtype=torch.float32)

    k_mse, _ = cache_mse.update(k_in, v_in, layer_idx=0)
    if center_keys and cache_mse.layers[0].c_k is not None:
        k_mse = k_mse + cache_mse.layers[0].c_k
    k_norm, _ = cache_norm.update(k_in, v_in, layer_idx=0)

    true_norms = torch.linalg.norm(k_in, dim=-1)
    err_mse = (torch.linalg.norm(k_mse, dim=-1) - true_norms).abs().mean().item()
    err_norm = (torch.linalg.norm(k_norm, dim=-1) - true_norms).abs().mean().item()
    # Affine-norm-preserving scale eliminates norm shrinkage down to FP16 scale quantization precision
    assert err_norm < 0.02, f"Expected near-zero norm error, got {err_norm}"
    assert err_norm < err_mse * 0.2, f"Expected norm error << MSE error ({err_norm} vs {err_mse})"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
