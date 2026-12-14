"""Opt-in STCQuant KV-cache hook for Halo inference and rollouts.

Supports exact C* 2-symbol warp-tiled FlashDecode (``STCQuant2SymCodec``),
1-symbol Gibbs-rANS, zero-rANS ``STCQuantTurboCodec`` (35 B/vec), and
affine-norm-preserving key scaling via ``HALO_KV_CACHE_MODE``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

from halo.env import env_flag, env_float, env_int, env_str

try:
    from stcquant.ball_codec import GibbsRANSCodec as _stc_GibbsRANSCodec
    from stcquant.ball_codec import find_kmax_for_rate as _stc_find_kmax_for_rate
    from stcquant.conformal import apply_inverse_transform as _stc_apply_inverse_transform
    from stcquant.conformal import apply_transform as _stc_apply_transform
    from stcquant.conformal import center_keys_prefix as _stc_center_keys_prefix
    from stcquant.conformal import make_rht_signs as _stc_make_rht_signs
    from stcquant.fused_attention import STCQuant2SymCodec as _stc_STCQuant2SymCodec
    from stcquant.fused_attention import STCQuantTurboCodec as _stc_STCQuantTurboCodec
    from stcquant.sstcq import SSTCQQuantizer as _stc_SSTCQQuantizer
except ImportError:
    _stc_GibbsRANSCodec = None
    _stc_find_kmax_for_rate = None
    _stc_apply_inverse_transform = None
    _stc_apply_transform = None
    _stc_center_keys_prefix = None
    _stc_make_rht_signs = None
    _stc_STCQuant2SymCodec = None
    _stc_STCQuantTurboCodec = None
    _stc_SSTCQQuantizer = None

logger = logging.getLogger(__name__)

_STATES_TO_NU = {16: 4, 64: 6, 256: 8}
_VALID_MODES = ("stcquant", "stcquant-turbo")
_VALID_CODECS = ("auto", "2sym", "1sym")


@dataclass(frozen=True)
class CStarKVCacheConfig:
    """Configuration for STCQuant (C* / Turbo) KV-cache quantization."""

    bits_k: float = 4.0
    bits_v: float = 4.0
    states: int = 64
    center_keys: bool = True
    skip_sinks: int = 4
    center_window: int = 256
    tol_delta: float = 0.02
    seed: int = 2026
    packed: bool = True
    mode: str = "stcquant"
    codec: str = "auto"
    preserve_key_norm: bool = False
    antipodal: bool = True
    gap_tol: float = 0.01
    bytes_per_vec: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Unsupported STCQuant mode={self.mode!r}; expected one of {_VALID_MODES}.")
        if self.codec not in _VALID_CODECS:
            raise ValueError(f"Unsupported STCQuant codec={self.codec!r}; expected one of {_VALID_CODECS}.")
        if self.states not in _STATES_TO_NU:
            raise ValueError(
                f"Unsupported STCQuant trellis states={self.states}; expected one of {sorted(_STATES_TO_NU)}."
            )
        if self.bytes_per_vec is not None and (self.bytes_per_vec < 12 or self.bytes_per_vec % 2 != 0):
            raise ValueError(f"bytes_per_vec must be an even integer >= 12, got {self.bytes_per_vec}.")
        if self.mode == "stcquant-turbo" and self.states not in (16, 64):
            raise ValueError(
                f"STCQuantTurboCodec requires states in {{16, 64}} (nu in {{4, 6}}), got states={self.states}."
            )

    @property
    def nu(self) -> int:
        return _STATES_TO_NU[self.states]


def _is_supported_dim(dim: int) -> bool:
    if dim < 8:
        return False
    rem = dim
    while rem % 2 == 0:
        rem //= 2
    return rem in (1, 3)


def _load_stcquant() -> tuple[Any, ...]:
    if _stc_SSTCQQuantizer is None:
        raise ImportError(
            "HALO_KV_CACHE_MODE=stcquant / stcquant-turbo requires the 'stcquant' package "
            "(install with `uv pip install -e <path-to-stcquant>`)."
        )
    return (
        _stc_SSTCQQuantizer,
        _stc_GibbsRANSCodec,
        _stc_STCQuant2SymCodec,
        _stc_STCQuantTurboCodec,
        _stc_find_kmax_for_rate,
        _stc_apply_transform,
        _stc_apply_inverse_transform,
        _stc_center_keys_prefix,
        _stc_make_rht_signs,
    )


def _compute_affine_norm_preserving_scale(
    c_k_rot: torch.Tensor | None,
    u_dir: torch.Tensor,
    target_rot: torch.Tensor,
    s_mse: torch.Tensor,
) -> torch.Tensor:
    """Closed-form affine-norm-preserving scale s so ``||c_k + s * u_dir||_2 == ||target||_2``.

    Solves ``A s^2 + 2 B s + C = 0`` (``A = ||u_dir||^2``, ``B = <c_k, u_dir>``,
    ``C = ||c_k||^2 - ||target||^2``) and selects the root closest to ``s_mse`` when the
    discriminant is non-negative, or the optimal minimum-norm fallback ``-B / A`` otherwise.
    """
    a_val = (u_dir * u_dir).sum(dim=-1).clamp(min=1e-12)
    target_norm_sq = (target_rot * target_rot).sum(dim=-1).clamp(min=0.0)
    if c_k_rot is None:
        mag = torch.sqrt(target_norm_sq / a_val)
        return torch.where(s_mse >= 0.0, mag, -mag)

    b_val = (c_k_rot * u_dir).sum(dim=-1)
    c_norm_sq = (c_k_rot * c_k_rot).sum(dim=-1)
    c_val = c_norm_sq - target_norm_sq
    disc = b_val * b_val - a_val * c_val
    sqrt_disc = torch.sqrt(disc.clamp(min=0.0))
    s_plus = (-b_val + sqrt_disc) / a_val
    s_minus = (-b_val - sqrt_disc) / a_val
    s_root = torch.where((s_plus - s_mse).abs() <= (s_minus - s_mse).abs(), s_plus, s_minus)
    s_min = -b_val / a_val
    return torch.where(disc >= 0.0, s_root, s_min)


def _to_warptiled_u16(slots_u16: torch.Tensor) -> torch.Tensor:
    """Repack contiguous ``(..., slot_u16)`` uint16 slots into warp-tiled ``(ceil(N/32), slot_u16, 32)``."""
    slot_u16 = int(slots_u16.shape[-1])
    flat = slots_u16.reshape(-1, slot_u16)
    n_vecs = int(flat.shape[0])
    n_warps = (n_vecs + 31) // 32
    padded_n = n_warps * 32
    if padded_n != n_vecs:
        pad = torch.zeros((padded_n - n_vecs, slot_u16), dtype=flat.dtype, device=flat.device)
        flat = torch.cat([flat, pad], dim=0)
    return flat.reshape(n_warps, 32, slot_u16).transpose(1, 2).contiguous()


def _decode_2sym_u16_to_float(codec: Any, slots_u16: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact vectorized decoder for ``STCQuant2SymCodec`` uint16 slots -> ``(N, D)`` float32."""
    flat = slots_u16.reshape(-1, codec.slot_u16).to(torch.int32)
    n_vecs = int(flat.shape[0])
    dev = flat.device
    x = flat[:, 0].to(torch.int64) | (flat[:, 1].to(torch.int64) << 16)
    h2 = flat[:, 2]
    ptr = h2 >> 8
    state = h2 & 0xFF

    lut_pk = codec.lut_pk_t.to(device=dev, dtype=torch.int64)
    hom_s8 = codec.hom_s8_t.to(device=dev)
    hom_t8 = codec.hom_t8_t.to(device=dev)
    q_bits = int(codec.q_bits)
    q_mask = (1 << q_bits) - 1
    l_val = int(codec.L)
    hdr = int(codec.hdr_u16)
    ar = torch.arange(n_vecs, device=dev)
    out = torch.empty((n_vecs, codec.D), dtype=torch.float32, device=dev)

    for blk in range(codec.D // 8):
        ms: list[torch.Tensor] = []
        for _ in range(4):
            sl = x & q_mask
            pk = lut_pk[sl]
            c_val = pk & 0x7FF
            f_val = (pk >> 11) & 0x7FF
            m0 = ((pk >> 22) & 0x1F).to(torch.int32)
            m1 = ((pk >> 27) & 0x1F).to(torch.int32)
            x = f_val * (x >> q_bits) + (sl - c_val)
            need = x < l_val
            ptr = torch.where(need, ptr - 1, ptr)
            w16 = flat[ar, hdr + ptr.clamp(0, codec.slot_u16 - hdr - 1)].to(torch.int64)
            x = torch.where(need, (x << 16) | w16, x)
            ms.append(m0)
            ms.append(m1)

        tau8 = torch.zeros(n_vecs, dtype=torch.int32, device=dev)
        for j, mj in enumerate(ms):
            tau8 = tau8 | (((mj ^ (mj >> 1)) & 1) << j)
        comb = hom_s8[state] ^ hom_t8[tau8]
        state = comb & 0xFF
        ym = comb >> 8
        d0 = blk * 8
        for j, mj in enumerate(ms):
            neg = (mj & 1) ^ ((ym >> j) & 1)
            val = (((mj << 1) | 1) ^ (-neg)) + neg
            out[:, d0 + j] = val.float()

    out.mul_(scales.reshape(-1, 1).float() * 0.5)
    return out


def _pack_and_scale_turbo_cpu(
    codec: Any, y_flat: torch.Tensor, m_u8: torch.Tensor, sign_mul: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch exact equivalent of ``stcquant_turbo_2b_pack_scale_kernel`` for CPU execution."""
    n_vecs, dim = y_flat.shape
    dev = y_flat.device
    m_i32 = m_u8.to(torch.int32) & 3
    m_t = torch.empty((dim // 16, n_vecs), dtype=torch.int32, device=dev)
    s_z = torch.zeros((n_vecs,), dtype=torch.int32, device=dev)

    for wi in range(dim // 16):
        word = torch.zeros((n_vecs,), dtype=torch.int32, device=dev)
        for j in range(16):
            mt = m_i32[:, wi * 16 + j]
            word = word | (mt << (2 * j))
            tau = (mt ^ (mt >> 1)) & 1
            y0 = s_z & 1
            s_z = (s_z >> 1) ^ ((-y0) & codec.m_tap) ^ ((-tau) & codec.b_tap)
        m_t[wi] = word

    s0 = torch.zeros((n_vecs,), dtype=torch.int32, device=dev)
    for jb in range(codec.nu):
        rmask = int(codec.inv_rows_t[jb].item())
        prod = s_z & rmask
        p = prod ^ (prod >> 4)
        p = p ^ (p >> 2)
        p = (p ^ (p >> 1)) & 1
        s0 = s0 | (p << jb)
    s0_u8 = s0.to(torch.uint8)

    u_unit = codec.decode_to_float(m_t, torch.ones((n_vecs,), dtype=torch.float32, device=dev), s0_u8) * sign_mul
    dot_yu = (y_flat * u_unit).sum(dim=-1)
    uu = (u_unit * u_unit).sum(dim=-1).clamp(min=1e-12)
    yy = (y_flat * y_flat).sum(dim=-1)
    sc = dot_yu / uu
    err = yy - sc * dot_yu
    return m_t, (sc * sign_mul).to(torch.float16), s0_u8, err


def _encode_turbo_rotated(
    codec: Any, y: torch.Tensor, *, antipodal: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode rotated vectors using Triton on CUDA or the exact PyTorch reference on CPU."""
    if y.is_cuda:
        return codec.encode_rotated(y, antipodal=antipodal)

    y_flat = y.float().reshape(-1, codec.D).contiguous()
    ynorm = torch.linalg.norm(y_flat, dim=-1, keepdim=True).clamp(min=1e-12)
    z = y_flat * (math.sqrt(codec.D) / ynorm)
    m_pos = codec._wava_torch(z)
    m_p, sc_p, s0_p, e_p = _pack_and_scale_turbo_cpu(codec, y_flat, m_pos, sign_mul=1.0)
    if not antipodal:
        return m_p, sc_p, s0_p
    m_neg = codec._wava_torch(-z)
    m_n, sc_n, s0_n, e_n = _pack_and_scale_turbo_cpu(codec, y_flat, m_neg, sign_mul=-1.0)
    take_neg = e_n < e_p
    return (
        torch.where(take_neg[None, :], m_n, m_p),
        torch.where(take_neg, sc_n, sc_p),
        torch.where(take_neg, s0_n, s0_p),
    )


class CStarKVLayer(DynamicLayer):
    """Per-layer DynamicLayer storing packed STCQuant slots + FP16 scales in VRAM.

    Supports three compact packed storage layouts with zero persistent BF16 K/V tensors:
      - ``2sym``: ``STCQuant2SymCodec`` uint16 2-symbol word-renorm slots + FP16 scales (CUDA).
      - ``1sym``: ``GibbsRANSCodec`` uint8 1-symbol slots + FP16 scales (CUDA).
      - ``turbo``: ``STCQuantTurboCodec`` int32 2-bit trellis words + FP16 scale + uint8 s0 (35 B/vec at D=128).
    """

    def __init__(
        self,
        layer_idx: int,
        cfg: CStarKVCacheConfig,
        quantizer: Any,
        codec_cache: dict[tuple[Any, ...], Any],
        ops: tuple[Any, ...],
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg
        self._quantizer = quantizer
        self._codec_cache = codec_cache
        (
            self._codec_1sym_cls,
            self._codec_2sym_cls,
            self._codec_turbo_cls,
            self._find_kmax_fn,
            self._apply_transform_fn,
            self._apply_inv_transform_fn,
            self._center_keys_fn,
            self._make_signs_fn,
        ) = ops
        self._signs_by_dim: dict[tuple[int, str], tuple[torch.Tensor, ...]] = {}
        self.c_k: torch.Tensor | None = None
        # Packed storage for C* (uint16 2sym or uint8 1sym) and scales
        self._storage_kind_k: str | None = None
        self._storage_kind_v: str | None = None
        self._slots_k: torch.Tensor | None = None
        self._scales_k: torch.Tensor | None = None
        self._slots_v: torch.Tensor | None = None
        self._scales_v: torch.Tensor | None = None
        # Packed storage for STCQuantTurboCodec: (D//16, B, H, T) int32 + (B, H, T) uint8 s0
        self._turbo_mt_k: torch.Tensor | None = None
        self._turbo_s0_k: torch.Tensor | None = None
        self._turbo_mt_v: torch.Tensor | None = None
        self._turbo_s0_v: torch.Tensor | None = None
        # Fallback uncompressed storage (CPU exact C* or unsupported head_dim)
        self.q_k: torch.Tensor | None = None
        self.q_v: torch.Tensor | None = None
        self._seq_len: int = 0
        self.total_vectors_k: int = 0
        self.total_vectors_v: int = 0
        self.last_head_dim: int = 0
        self.slot_bytes_k: int = 0
        self.slot_bytes_v: int = 0

    def get_seq_length(self, *args, **kwargs) -> int:
        return self._seq_len

    def _get_signs(self, dim: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        key = (dim, str(device))
        signs = self._signs_by_dim.get(key)
        if signs is None:
            signs = self._make_signs_fn(dim, seed=self.cfg.seed + 31 * self.layer_idx, device=device)
            self._signs_by_dim[key] = signs
        return signs

    def _get_turbo_codec(self, dim: int, device: torch.device) -> Any:
        key = ("turbo", dim, self.cfg.nu, str(device))
        codec = self._codec_cache.get(key)
        if codec is None:
            if self._codec_turbo_cls is None:
                raise ImportError("STCQuantTurboCodec is unavailable in the installed stcquant package.")
            codec = self._codec_turbo_cls(D=dim, nu=self.cfg.nu, device=str(device))
            self._codec_cache[key] = codec
        return codec

    def _get_cstar_codec(self, dim: int, rate: float, device: torch.device) -> tuple[str, Any]:
        key = ("cstar", self.cfg.codec, dim, float(rate), self.cfg.bytes_per_vec, self.cfg.nu, str(device))
        cached = self._codec_cache.get(key)
        if cached is not None:
            return cached

        want_2sym = (
            self.cfg.bytes_per_vec is not None
            or self.cfg.codec == "2sym"
            or (self.cfg.codec == "auto" and rate <= 2.5 and dim % 8 == 0 and self._codec_2sym_cls is not None)
        )
        if want_2sym:
            if self._codec_2sym_cls is None:
                raise ImportError("STCQuant2SymCodec is unavailable in the installed stcquant package.")
            try:
                if self.cfg.bytes_per_vec is not None and hasattr(self._codec_2sym_cls, "from_byte_budget"):
                    codec = self._codec_2sym_cls.from_byte_budget(
                        D=dim, bytes_per_vec=int(self.cfg.bytes_per_vec), nu=self.cfg.nu, device=str(device)
                    )
                else:
                    codec = self._codec_2sym_cls(D=dim, rate_bpe=rate, nu=self.cfg.nu, device=str(device))
                pair = ("2sym", codec)
                self._codec_cache[key] = pair
                return pair
            except ValueError:
                if self.cfg.codec == "2sym" or self.cfg.bytes_per_vec is not None:
                    raise

        k_max, _ = self._find_kmax_fn(dim, rate)
        codec = self._codec_1sym_cls(dim, k_max, self.cfg.nu, device=str(device))
        pair = ("1sym", codec)
        self._codec_cache[key] = pair
        return pair

    def _rotated_key_reference(
        self, orig_key: torch.Tensor, signs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        dim = int(orig_key.shape[-1])
        k_rot = self._apply_transform_fn(orig_key.float(), signs=signs).reshape(-1, dim)
        if self.c_k is None:
            return None, k_rot
        c_exp = self.c_k.expand_as(orig_key)
        c_rot = self._apply_transform_fn(c_exp.float(), signs=signs).reshape(-1, dim)
        return c_rot, k_rot

    def _encode_cstar_packed(
        self,
        x: torch.Tensor,
        rate: float,
        *,
        orig_key: torch.Tensor | None = None,
    ) -> tuple[str, torch.Tensor, torch.Tensor, int]:
        lead = x.shape[:-1]
        dim = int(x.shape[-1])
        signs = self._get_signs(dim, x.device)
        kind, codec = self._get_cstar_codec(dim, rate, x.device)
        y = self._apply_transform_fn(x.float(), signs=signs)
        y_flat = y.reshape(-1, dim)
        n_vecs = int(y_flat.shape[0])
        c_rot, k_rot = (
            self._rotated_key_reference(orig_key, signs)
            if (orig_key is not None and self.cfg.preserve_key_norm)
            else (None, None)
        )

        if kind == "1sym" and k_rot is None:
            slots, scales = self._quantizer.encode_rotated_packed(
                y, rate, codec, mu=0.0, tol_delta=self.cfg.tol_delta
            )
            return kind, slots, scales, int(codec.slot_bytes)

        if kind == "2sym" and k_rot is None and y_flat.is_cuda and hasattr(codec, "encode_rotated_fast"):
            tiles_wt, scales_fp16 = codec.encode_rotated_fast(y_flat, antipodal=self.cfg.antipodal)
            slots_flat = tiles_wt.transpose(1, 2).reshape(-1, codec.slot_u16)[:n_vecs].contiguous()
            return kind, slots_flat.reshape(*lead, codec.slot_u16), scales_fp16.reshape(*lead), int(codec.slot_bytes)

        k_max = int(codec.K_max)
        chunk = self._quantizer._auto_chunk(n_vecs, dim)
        scales_out = torch.empty((n_vecs,), dtype=torch.float16, device=y.device)
        if kind == "2sym":
            slots_out = torch.empty((n_vecs, codec.slot_u16), dtype=torch.uint16, device=y.device)
        else:
            slots_out = torch.empty((n_vecs, codec.slot_bytes), dtype=torch.uint8, device=y.device)

        encode_fn = getattr(self._quantizer, "_encode_ball_with_sign_certified", None)
        for st in range(0, n_vecs, chunk):
            en = min(st + chunk, n_vecs)
            yb = y_flat[st:en]
            if encode_fn is not None:
                u_tb, sign = encode_fn(yb, k_max, self.cfg.tol_delta, gap_tol=self.cfg.gap_tol)
            else:
                u_tb, sign = self._quantizer._encode_ball_with_sign(yb, k_max, self.cfg.tol_delta)
            u_signed = u_tb * sign.float().unsqueeze(-1)
            s_mse = (yb * u_signed).sum(dim=-1) / (u_signed * u_signed).sum(dim=-1).clamp(min=1e-12)
            if k_rot is not None:
                c_b = c_rot[st:en] if c_rot is not None else None
                sc = _compute_affine_norm_preserving_scale(c_b, u_signed, k_rot[st:en], s_mse)
            else:
                sc = s_mse
            m_i16 = ((u_tb.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
            if kind == "2sym":
                tiles_wt = codec.pack_magnitudes(m_i16)
                slots_out[st:en] = tiles_wt.transpose(1, 2).reshape(-1, codec.slot_u16)[: en - st]
            else:
                slots_out[st:en] = codec.encode_gpu(m_i16)
            scales_out[st:en] = (sc * sign.float()).to(torch.float16)

        last_dim = codec.slot_u16 if kind == "2sym" else codec.slot_bytes
        return kind, slots_out.reshape(*lead, last_dim), scales_out.reshape(*lead), int(codec.slot_bytes)

    def _decode_cstar_packed(
        self,
        kind: str,
        slots: torch.Tensor,
        scales: torch.Tensor,
        dim: int,
        rate: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        lead = slots.shape[:-1]
        signs = self._get_signs(dim, slots.device)
        _, codec = self._get_cstar_codec(dim, rate, slots.device)
        if kind == "2sym":
            u_rot = _decode_2sym_u16_to_float(codec, slots, scales)
        else:
            flat_slots = slots.reshape(-1, codec.slot_bytes)
            flat_scales = scales.reshape(-1)
            sign = torch.where(flat_scales < 0, -1, 1).to(torch.int8)
            abs_scale = flat_scales.abs().float()
            u_rot = codec.decode_reconstruct_gpu(flat_slots, sign, abs_scale)
        x_hat = self._apply_inv_transform_fn(u_rot, signs=signs)
        return x_hat.reshape(*lead, dim).to(out_dtype)

    def _encode_turbo_packed(
        self,
        x: torch.Tensor,
        *,
        orig_key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        lead = x.shape[:-1]
        dim = int(x.shape[-1])
        signs = self._get_signs(dim, x.device)
        codec = self._get_turbo_codec(dim, x.device)
        y = self._apply_transform_fn(x.float(), signs=signs)
        m_t, scales, s0 = _encode_turbo_rotated(codec, y, antipodal=self.cfg.antipodal)
        if orig_key is not None and self.cfg.preserve_key_norm:
            c_rot, k_rot = self._rotated_key_reference(orig_key, signs)
            u_unit = codec.decode_to_float(m_t, torch.ones_like(scales), s0)
            s_norm = _compute_affine_norm_preserving_scale(c_rot, u_unit, k_rot, scales.float())
            scales = s_norm.to(torch.float16)
        return m_t.reshape(dim // 16, *lead), scales.reshape(*lead), s0.reshape(*lead), int(codec.bytes_per_vec)

    def _decode_turbo_packed(
        self,
        m_t: torch.Tensor,
        scales: torch.Tensor,
        s0: torch.Tensor,
        dim: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        lead = scales.shape
        signs = self._get_signs(dim, scales.device)
        codec = self._get_turbo_codec(dim, scales.device)
        u_rot = codec.decode_to_float(m_t.reshape(dim // 16, -1), scales.reshape(-1), s0.reshape(-1))
        x_hat = self._apply_inv_transform_fn(u_rot, signs=signs)
        return x_hat.reshape(*lead, dim).to(out_dtype)

    def _quantize_unpacked(
        self,
        x: torch.Tensor,
        rate: float,
        *,
        orig_key: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dim = int(x.shape[-1])
        if not _is_supported_dim(dim):
            return x
        signs = self._get_signs(dim, x.device)
        flat = x.reshape(-1, dim)
        if orig_key is not None and self.cfg.preserve_key_norm:
            y = self._apply_transform_fn(flat.float(), signs=signs)
            k_max, _ = self._find_kmax_fn(dim, rate)
            u_tb, sign = self._quantizer._encode_ball_with_sign(y, k_max, self.cfg.tol_delta)
            u_signed = u_tb * sign.float().unsqueeze(-1)
            s_mse = (y * u_signed).sum(dim=-1) / (u_signed * u_signed).sum(dim=-1).clamp(min=1e-12)
            c_rot, k_rot = self._rotated_key_reference(orig_key, signs)
            sc = _compute_affine_norm_preserving_scale(c_rot, u_signed, k_rot, s_mse)
            q_flat = self._apply_inv_transform_fn(u_signed * sc.unsqueeze(-1), signs=signs)
            return q_flat.reshape_as(x).to(x.dtype)
        q_flat = self._quantizer.quantize(flat, rate_bpe=rate, mu=0.0, signs=signs, tol_delta=self.cfg.tol_delta)
        return q_flat.reshape_as(x)

    def resident_vram_bytes(self) -> int:
        """Exact byte count of persistent tensors resident in this layer."""
        total = 0
        for t in (
            self._slots_k,
            self._scales_k,
            self._slots_v,
            self._scales_v,
            self._turbo_mt_k,
            self._turbo_s0_k,
            self._turbo_mt_v,
            self._turbo_s0_v,
            self.q_k,
            self.q_v,
            self.c_k,
        ):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total

    def clone_layer(self) -> CStarKVLayer:
        """Clone compact packed buffers for prefix-shared multi-question inference."""
        dup = CStarKVLayer(
            self.layer_idx,
            self.cfg,
            self._quantizer,
            self._codec_cache,
            (
                self._codec_1sym_cls,
                self._codec_2sym_cls,
                self._codec_turbo_cls,
                self._find_kmax_fn,
                self._apply_transform_fn,
                self._apply_inv_transform_fn,
                self._center_keys_fn,
                self._make_signs_fn,
            ),
        )
        dup._signs_by_dim = self._signs_by_dim
        dup.c_k = self.c_k.clone() if self.c_k is not None else None
        dup._storage_kind_k = self._storage_kind_k
        dup._storage_kind_v = self._storage_kind_v
        dup._slots_k = self._slots_k.clone() if self._slots_k is not None else None
        dup._scales_k = self._scales_k.clone() if self._scales_k is not None else None
        dup._slots_v = self._slots_v.clone() if self._slots_v is not None else None
        dup._scales_v = self._scales_v.clone() if self._scales_v is not None else None
        dup._turbo_mt_k = self._turbo_mt_k.clone() if self._turbo_mt_k is not None else None
        dup._turbo_s0_k = self._turbo_s0_k.clone() if self._turbo_s0_k is not None else None
        dup._turbo_mt_v = self._turbo_mt_v.clone() if self._turbo_mt_v is not None else None
        dup._turbo_s0_v = self._turbo_s0_v.clone() if self._turbo_s0_v is not None else None
        dup.q_k = self.q_k.clone() if self.q_k is not None else None
        dup.q_v = self.q_v.clone() if self.q_v is not None else None
        dup._seq_len = self._seq_len
        dup.total_vectors_k = self.total_vectors_k
        dup.total_vectors_v = self.total_vectors_v
        dup.last_head_dim = self.last_head_dim
        dup.slot_bytes_k = self.slot_bytes_k
        dup.slot_bytes_v = self.slot_bytes_v
        dup.is_initialized = self.is_initialized
        if hasattr(self, "dtype"):
            dup.dtype = self.dtype
        if hasattr(self, "device"):
            dup.device = self.device
        return dup

    def fused_gqa_decode(
        self,
        q_states: torch.Tensor,
        *,
        block_n: int = 128,
        num_warps: int = 2,
    ) -> torch.Tensor:
        """Zero-materialization GQA FlashDecode over packed ``STCQuant2SymCodec`` or ``STCQuantTurboCodec`` KV state."""
        if not self.is_initialized or self._seq_len <= 0:
            raise RuntimeError("Cannot run fused_gqa_decode on an empty CStarKVLayer.")
        if not q_states.is_cuda:
            raise RuntimeError("fused_gqa_decode requires CUDA tensors.")

        squeeze_seq = q_states.ndim == 3
        q4 = q_states.unsqueeze(2) if squeeze_seq else q_states
        if q4.ndim != 4 or q4.shape[2] != 1:
            raise ValueError(f"fused_gqa_decode expects decode query shape (B, H_q, 1, D), got {tuple(q_states.shape)}.")
        bsz, n_q, _, dim = q4.shape
        if dim != self.last_head_dim:
            raise ValueError(f"Query head_dim={dim} does not match cached head_dim={self.last_head_dim}.")

        signs = self._get_signs(dim, q4.device)
        q_rot_full = self._apply_transform_fn(q4.float(), signs=signs)

        if self._storage_kind_k == "turbo" and self._storage_kind_v == "turbo":
            assert self._turbo_mt_k is not None and self._scales_k is not None and self._turbo_s0_k is not None
            assert self._turbo_mt_v is not None and self._scales_v is not None and self._turbo_s0_v is not None
            n_kv = int(self._scales_k.shape[1])
            if n_q % n_kv != 0:
                raise ValueError(f"H_q={n_q} must be divisible by H_kv={n_kv}.")
            g_rep = n_q // n_kv
            q_rot = q_rot_full.reshape(bsz * n_kv, g_rep, dim)
            codec = self._get_turbo_codec(dim, q4.device)
            o_rot = codec.fused_gqa_decode_turbo(
                q_rot,
                self._turbo_mt_k.reshape(dim // 16, -1),
                self._scales_k.reshape(-1),
                self._turbo_s0_k.reshape(-1),
                self._turbo_mt_v.reshape(dim // 16, -1),
                self._scales_v.reshape(-1),
                self._turbo_s0_v.reshape(-1),
                n_tok=self._seq_len,
                out_dtype=torch.float32,
                block_n=block_n,
                num_warps=num_warps,
            )
        elif self._storage_kind_k == "2sym" and self._storage_kind_v == "2sym":
            if self.cfg.bits_k != self.cfg.bits_v:
                raise ValueError(
                    "fused_gqa_decode with STCQuant2SymCodec requires bits_k == bits_v "
                    f"(got bits_k={self.cfg.bits_k}, bits_v={self.cfg.bits_v})."
                )
            assert self._slots_k is not None and self._scales_k is not None
            assert self._slots_v is not None and self._scales_v is not None
            n_kv = int(self._scales_k.shape[1])
            if n_q % n_kv != 0:
                raise ValueError(f"H_q={n_q} must be divisible by H_kv={n_kv}.")
            g_rep = n_q // n_kv
            q_rot = q_rot_full.reshape(bsz * n_kv, g_rep, dim)
            _, codec = self._get_cstar_codec(dim, self.cfg.bits_k, q4.device)
            o_rot = codec.fused_gqa_decode_warptiled(
                q_rot,
                _to_warptiled_u16(self._slots_k),
                self._scales_k.reshape(-1),
                _to_warptiled_u16(self._slots_v),
                self._scales_v.reshape(-1),
                n_tok=self._seq_len,
                out_dtype=torch.float32,
                block_n=block_n,
                num_warps=num_warps,
            )
        else:
            raise RuntimeError(
                "fused_gqa_decode requires packed STCQuant2SymCodec ('2sym') or STCQuantTurboCodec ('turbo') storage; "
                f"got K={self._storage_kind_k!r}, V={self._storage_kind_v!r}."
            )

        out = self._apply_inv_transform_fn(o_rot, signs=signs).reshape(bsz, n_q, 1, dim).to(q_states.dtype)
        return out.squeeze(2) if squeeze_seq else out

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dim = int(key_states.shape[-1])
        kf = key_states.float()
        vf = value_states.float()
        if self.cfg.center_keys:
            if self.c_k is None:
                kc, self.c_k = self._center_keys_fn(kf, skip_sinks=self.cfg.skip_sinks, window=self.cfg.center_window)
            else:
                kc = kf - self.c_k
        else:
            kc = kf

        self.last_head_dim = dim
        n_vecs = int(key_states.numel() // max(dim, 1))
        self.total_vectors_k += n_vecs
        self.total_vectors_v += n_vecs
        self._seq_len += int(key_states.shape[-2])
        orig_key = kf if self.cfg.preserve_key_norm else None

        if self.cfg.mode == "stcquant-turbo" and self.cfg.packed and dim % 16 == 0 and _is_supported_dim(dim):
            mt_k, sc_k, s0_k, bpv_k = self._encode_turbo_packed(kc, orig_key=orig_key)
            mt_v, sc_v, s0_v, bpv_v = self._encode_turbo_packed(vf)
            self._storage_kind_k = "turbo"
            self._storage_kind_v = "turbo"
            self.slot_bytes_k = bpv_k
            self.slot_bytes_v = bpv_v
            if self._turbo_mt_k is None:
                self._turbo_mt_k, self._scales_k, self._turbo_s0_k = mt_k, sc_k, s0_k
                self._turbo_mt_v, self._scales_v, self._turbo_s0_v = mt_v, sc_v, s0_v
            else:
                self._turbo_mt_k = torch.cat([self._turbo_mt_k, mt_k], dim=-1)
                self._scales_k = torch.cat([self._scales_k, sc_k], dim=-1)
                self._turbo_s0_k = torch.cat([self._turbo_s0_k, s0_k], dim=-1)
                self._turbo_mt_v = torch.cat([self._turbo_mt_v, mt_v], dim=-1)
                self._scales_v = torch.cat([self._scales_v, sc_v], dim=-1)
                self._turbo_s0_v = torch.cat([self._turbo_s0_v, s0_v], dim=-1)

            self.is_initialized = True
            self.dtype = key_states.dtype
            self.device = key_states.device
            self.keys = None
            self.values = None
            kq_full = self._decode_turbo_packed(
                self._turbo_mt_k, self._scales_k, self._turbo_s0_k, dim, key_states.dtype
            )
            vq_full = self._decode_turbo_packed(
                self._turbo_mt_v, self._scales_v, self._turbo_s0_v, dim, value_states.dtype
            )
            if self.cfg.preserve_key_norm and self.c_k is not None:
                kq_full = (kq_full.float() + self.c_k).to(key_states.dtype)
            return kq_full, vq_full

        use_packed = self.cfg.packed and key_states.is_cuda and _is_supported_dim(dim)
        if use_packed:
            kind_k, sk_new, sck_new, sb_k = self._encode_cstar_packed(kc, self.cfg.bits_k, orig_key=orig_key)
            kind_v, sv_new, scv_new, sb_v = self._encode_cstar_packed(vf, self.cfg.bits_v)
            self._storage_kind_k = kind_k
            self._storage_kind_v = kind_v
            self.slot_bytes_k = sb_k
            self.slot_bytes_v = sb_v
            if self._slots_k is None:
                self._slots_k, self._scales_k = sk_new, sck_new
                self._slots_v, self._scales_v = sv_new, scv_new
            else:
                self._slots_k = torch.cat([self._slots_k, sk_new], dim=-2)
                self._scales_k = torch.cat([self._scales_k, sck_new], dim=-1)
                self._slots_v = torch.cat([self._slots_v, sv_new], dim=-2)
                self._scales_v = torch.cat([self._scales_v, scv_new], dim=-1)

            self.is_initialized = True
            self.dtype = key_states.dtype
            self.device = key_states.device
            self.keys = None
            self.values = None
            kq_full = self._decode_cstar_packed(
                kind_k, self._slots_k, self._scales_k, dim, self.cfg.bits_k, key_states.dtype
            )
            vq_full = self._decode_cstar_packed(
                kind_v, self._slots_v, self._scales_v, dim, self.cfg.bits_v, value_states.dtype
            )
            if self.cfg.preserve_key_norm and self.c_k is not None:
                kq_full = (kq_full.float() + self.c_k).to(key_states.dtype)
            return kq_full, vq_full

        kq = self._quantize_unpacked(kc, self.cfg.bits_k, orig_key=orig_key)
        if self.cfg.preserve_key_norm and self.c_k is not None:
            kq = kq.float() + self.c_k
        kq = kq.to(key_states.dtype)
        vq = self._quantize_unpacked(vf, self.cfg.bits_v).to(value_states.dtype)
        if not self.is_initialized:
            self.lazy_initialization(kq, vq)
            self.keys = None
            self.values = None
            self.q_k, self.q_v = kq, vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2)
            self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


class CStarKVCache(DynamicCache):
    """Drop-in Hugging Face DynamicCache backed by packed STCQuant (C* / Turbo) storage."""

    def __init__(
        self,
        num_layers: int,
        cfg: CStarKVCacheConfig | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.cfg = cfg or CStarKVCacheConfig()
        (
            quant_cls,
            codec_1sym_cls,
            codec_2sym_cls,
            codec_turbo_cls,
            find_kmax_fn,
            tf_fn,
            inv_tf_fn,
            center_fn,
            signs_fn,
        ) = _load_stcquant()
        self._quantizer = quant_cls(nu=self.cfg.nu, device=device, tol_delta=self.cfg.tol_delta)
        self._codec_cache: dict[tuple[Any, ...], Any] = {}
        ops = (
            codec_1sym_cls,
            codec_2sym_cls,
            codec_turbo_cls,
            find_kmax_fn,
            tf_fn,
            inv_tf_fn,
            center_fn,
            signs_fn,
        )
        self.layers = [
            CStarKVLayer(idx, self.cfg, self._quantizer, self._codec_cache, ops) for idx in range(num_layers)
        ]

    def clone(self) -> CStarKVCache:
        """Clone the packed KV cache so multiple queries can share a prefilled long-context prefix."""
        dup = DynamicCache.__new__(CStarKVCache)
        DynamicCache.__init__(dup)
        dup.cfg = self.cfg
        dup._quantizer = self._quantizer
        dup._codec_cache = self._codec_cache
        dup.layers = [layer.clone_layer() if isinstance(layer, CStarKVLayer) else layer for layer in self.layers]
        return dup

    def fused_gqa_decode(
        self,
        q_states: torch.Tensor,
        layer_idx: int,
        *,
        block_n: int = 128,
        num_warps: int = 2,
    ) -> torch.Tensor:
        """Dispatch zero-materialization GQA FlashDecode for ``layer_idx``."""
        layer = self.layers[layer_idx]
        if not isinstance(layer, CStarKVLayer):
            raise TypeError(f"Layer {layer_idx} is not a CStarKVLayer.")
        return layer.fused_gqa_decode(q_states, block_n=block_n, num_warps=num_warps)

    def resident_vram_bytes(self) -> int:
        """Sum of actual tensor bytes currently allocated across all KV-cache layers."""
        return sum(layer.resident_vram_bytes() for layer in self.layers if isinstance(layer, CStarKVLayer))

    def compression_stats(self) -> dict[str, float | int]:
        """Return real resident packed bytes and theoretical ideal packed bytes vs. BF16."""
        bf16_bytes = 0
        ideal_packed_bytes = 0
        resident_bytes = self.resident_vram_bytes()
        for layer in self.layers:
            if not isinstance(layer, CStarKVLayer) or layer.last_head_dim == 0:
                continue
            d = layer.last_head_dim
            bf16_bytes += (layer.total_vectors_k + layer.total_vectors_v) * d * 2
            if self.cfg.mode == "stcquant-turbo":
                bpv = (d // 4) + 3
                ideal_packed_bytes += (layer.total_vectors_k + layer.total_vectors_v) * bpv
            else:
                bytes_per_k = math.ceil((self.cfg.bits_k * d + 16.0) / 8.0)
                bytes_per_v = math.ceil((self.cfg.bits_v * d + 16.0) / 8.0)
                ideal_packed_bytes += layer.total_vectors_k * bytes_per_k + layer.total_vectors_v * bytes_per_v
        real_ratio = (bf16_bytes / resident_bytes) if resident_bytes > 0 else 1.0
        ideal_ratio = (bf16_bytes / ideal_packed_bytes) if ideal_packed_bytes > 0 else 1.0
        return {
            "bf16_bytes": bf16_bytes,
            "resident_vram_bytes": resident_bytes,
            "real_compression_ratio": round(real_ratio, 3),
            "real_effective_bits_per_coord": round(16.0 / real_ratio, 4) if real_ratio > 0 else 16.0,
            "ideal_packed_bytes": ideal_packed_bytes,
            "ideal_compression_ratio": round(ideal_ratio, 3),
            "seq_len": self.get_seq_length(),
        }


def resolve_kv_cache_config_from_env() -> CStarKVCacheConfig | None:
    """Resolve a ``CStarKVCacheConfig`` from ``HALO_KV_CACHE_*`` env knobs, or ``None`` when disabled."""
    raw_mode = (env_str("HALO_KV_CACHE_MODE", "") or "").strip().lower()
    if not raw_mode or raw_mode in ("none", "off", "bf16", "default"):
        return None
    if raw_mode in ("stcquant", "cstar"):
        mode = "stcquant"
        default_codec = "auto"
        default_bits = 4.0
        default_states = 64
    elif raw_mode in ("stcquant-2sym", "stcquant-exact"):
        mode = "stcquant"
        default_codec = "2sym"
        default_bits = 2.0
        default_states = 16 if raw_mode == "stcquant-exact" else 64
    elif raw_mode in ("stcquant-turbo", "turbo"):
        mode = "stcquant-turbo"
        default_codec = "auto"
        default_bits = 2.0
        default_states = 16
    else:
        raise ValueError(
            f"Unsupported HALO_KV_CACHE_MODE={raw_mode!r}; "
            "expected 'stcquant', 'stcquant-2sym', 'stcquant-turbo', 'cstar', or unset."
        )

    bits = env_float("HALO_KV_CACHE_BITS", default_bits)
    bits_k = env_float("HALO_KV_CACHE_BITS_K", bits)
    bits_v = env_float("HALO_KV_CACHE_BITS_V", bits)
    states = env_int("HALO_KV_CACHE_STATES", default_states)
    center_keys = env_flag("HALO_KV_CACHE_CENTER_KEYS", True)
    tol_delta = env_float("HALO_KV_CACHE_TOL_DELTA", 0.02)
    packed = env_flag("HALO_KV_CACHE_PACKED", True)
    codec = (env_str("HALO_KV_CACHE_CODEC", default_codec) or default_codec).strip().lower()
    preserve_key_norm = env_flag("HALO_KV_CACHE_PRESERVE_KEY_NORM", False)
    antipodal = env_flag("HALO_KV_CACHE_ANTIPODAL", True)
    raw_bpv = env_int("HALO_KV_CACHE_BYTES_PER_VEC", 0)
    bytes_per_vec = raw_bpv if raw_bpv > 0 else None
    return CStarKVCacheConfig(
        bits_k=bits_k,
        bits_v=bits_v,
        states=states,
        center_keys=center_keys,
        tol_delta=tol_delta,
        packed=packed,
        mode=mode,
        codec=codec,
        preserve_key_norm=preserve_key_norm,
        antipodal=antipodal,
        bytes_per_vec=bytes_per_vec,
    )


def build_rollout_kv_cache(model_config: Any, device: torch.device | str = "cuda") -> CStarKVCache | None:
    """Build an opt-in ``CStarKVCache`` for ``model.generate()`` when ``HALO_KV_CACHE_MODE`` is enabled."""
    cfg = resolve_kv_cache_config_from_env()
    if cfg is None:
        return None
    text_cfg = getattr(model_config, "text_config", model_config)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    if num_layers <= 0:
        logger.warning("Skipping CStarKVCache: model config has no positive num_hidden_layers.")
        return None
    return CStarKVCache(num_layers=num_layers, cfg=cfg, device=device)
