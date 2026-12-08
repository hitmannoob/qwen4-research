"""Fused Triton INT4 Flash-Decoding & Paired Cross-Layer Absorbed Attention (X-MLA / KV-Share) Kernels.

Designed for Qwen/Qwen4-35B-A3B (10 full-attention QSA layers, 16 Q heads, 2 KV heads, head_dim=256,
partial_rotary_factor=0.25), delivering:
  1. `triton_int4_gqa_decode`:     3.76x real VRAM (10 INT4 layers, GQA 16:2, Split-K Flash-Decoding).
  2. `triton_kvshare_int4_decode`: 7.53x real VRAM (5 INT4 anchors -> 10 layers, single HBM pass per pair).
  3. `triton_xmla_int4_decode`:   15.06x real VRAM (5 r=512 INT4 latents -> 10 layers, single HBM pass per pair
                                  with O(1) V-absorption and O(1) 75%-NoPE K-absorption).

Bit-packing layout (Triton-friendly half-split per group of 64):
  For a tensor X of shape [..., D] with D % 64 == 0 and G = D // 64 groups:
    Each group of 64 floats is quantized symmetrically to signed int4 in [-7, +7] using one bf16 scale.
    Within each group g, elements [0..31] occupy the LOW 4 bits of packed_u8[..., g*32 : (g+1)*32],
    and elements [32..63] occupy the HIGH 4 bits of packed_u8[..., g*32 : (g+1)*32].
  This eliminates ALL nibble-interleaving shuffles inside Triton: a single coalesced uint8 load
  immediately yields `lo` ([BLOCK_N, D//2]) and `hi` ([BLOCK_N, D//2]) ready for Tensor Core `tl.dot`.
"""

import math
import torch
import triton
import triton.language as tl


# =============================================================================
# 1. TRITON-OPTIMIZED HALF-SPLIT INT4 PACKING / UNPACKING (GROUP SIZE = 64)
# =============================================================================

def pack_int4_halfsplit(x: torch.Tensor, group_size: int = 64):
    """Pack [..., D] tensor into (packed_u8 [..., D//2], scales_bf16 [..., D//64])."""
    assert group_size == 64, "Triton kernels are specialized for group_size=64"
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % 64 == 0
    G = D // 64
    xf = x.float().reshape(-1, G, 64)
    scales = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0  # (N, G, 1)
    q = (xf / scales).round().clamp(-7.0, 7.0).to(torch.int8) + 8       # [1..15]
    q_u8 = q.to(torch.uint8)
    lo = q_u8[..., :32]  # (N, G, 32)
    hi = q_u8[..., 32:]  # (N, G, 32)
    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)                           # (N, G, 32)
    packed = packed.reshape(*orig_shape[:-1], D // 2).contiguous()
    scales_bf16 = scales.squeeze(-1).reshape(*orig_shape[:-1], G).to(torch.bfloat16).contiguous()
    return packed, scales_bf16


def unpack_int4_halfsplit(packed: torch.Tensor, scales: torch.Tensor, out_dtype=torch.float32):
    """Reference unpacker returning standard [..., D] order."""
    orig = packed.shape[:-1]
    D_half = packed.shape[-1]
    G = D_half // 32
    p = packed.reshape(-1, G, 32)
    sc = scales.float().reshape(-1, G, 1)
    lo = ((p & 0x0F).to(torch.int8) - 8).float() * sc
    hi = (((p >> 4) & 0x0F).to(torch.int8) - 8).float() * sc
    out = torch.cat([lo, hi], dim=-1).reshape(*orig, D_half * 2)
    return out.to(out_dtype)


def split_q_halfsplit(q: torch.Tensor):
    """Reorder [..., D] query into (q_lo [..., D//2], q_hi [..., D//2]) matching pack_int4_halfsplit."""
    orig = q.shape[:-1]
    D = q.shape[-1]
    G = D // 64
    qg = q.reshape(*orig, G, 64)
    q_lo = qg[..., :32].reshape(*orig, D // 2).contiguous()
    q_hi = qg[..., 32:].reshape(*orig, D // 2).contiguous()
    return q_lo, q_hi


def merge_o_halfsplit(o_lo: torch.Tensor, o_hi: torch.Tensor):
    """Inverse of split_q_halfsplit: (o_lo [..., D//2], o_hi [..., D//2]) -> [..., D]."""
    orig = o_lo.shape[:-1]
    D_half = o_lo.shape[-1]
    G = D_half // 32
    lo = o_lo.reshape(*orig, G, 32)
    hi = o_hi.reshape(*orig, G, 32)
    return torch.cat([lo, hi], dim=-1).reshape(*orig, D_half * 2)


# =============================================================================
# 2. KERNEL A: FUSED INT4 FLASH-DECODING FOR STANDARD GQA (16 Q HEADS, 2 KV HEADS, D=256)
#    (3.76x REAL PHYSICAL VRAM — ZERO INTERMEDIATE HBM UNPACKING!)
# =============================================================================

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["S", "NUM_SPLITS"],
)
@triton.jit
def _int4_gqa_splitk_stage1(
    Q_lo_ptr, Q_hi_ptr,          # [B, 2, 8, 128] bf16 (grouped by 2 KV heads x 8 Q heads!)
    Kp_ptr, Ks_ptr,              # [B, 2, S, 128] uint8, [B, 2, S, 4] bf16
    Vp_ptr, Vs_ptr,              # [B, 2, S, 128] uint8, [B, 2, S, 4] bf16
    Part_lo_ptr, Part_hi_ptr,    # [B, 2, NUM_SPLITS, 8, 128] fp32
    Lse_ptr,                     # [B, 2, NUM_SPLITS, 8] fp32
    stride_qb, stride_qg, stride_qh, stride_qd,
    stride_kb, stride_kg, stride_ks, stride_kd,
    stride_sb, stride_sg, stride_ss, stride_sd,
    stride_pb, stride_pg, stride_pp, stride_ph, stride_pd,
    stride_lb, stride_lg, stride_lp, stride_lh,
    S,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid: (B * 2, NUM_SPLITS) — each program handles 8 Q heads sharing 1 KV head over one split of S!
    bg = tl.program_id(0)
    sp = tl.program_id(1)
    b = bg // 2
    g = bg % 2

    # Pad 8 Q heads -> 16 rows for fast Blackwell Tensor Core tl.dot (M >= 16)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < 8
    offs_d = tl.arange(0, 128)      # D//2 = 128
    offs_sc = offs_d // 32          # maps each of 128 cols to its scale group [0..3]

    # Load Q_lo and Q_hi once into registers: [16, 128] bf16
    q_base = b * stride_qb + g * stride_qg
    q_lo = tl.load(Q_lo_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    q_hi = tl.load(Q_hi_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)

    # Split range over [0, S)
    chunk = tl.cdiv(S, NUM_SPLITS)
    start_n = sp * chunk
    end_n = tl.minimum(start_n + chunk, S)

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc_lo = tl.zeros([16, 128], dtype=tl.float32)
    acc_hi = tl.zeros([16, 128], dtype=tl.float32)

    kv_base = b * stride_kb + g * stride_kg
    sc_base = b * stride_sb + g * stride_sg
    offs_n0 = tl.arange(0, BLOCK_N)

    for cur_n in range(start_n, end_n, BLOCK_N):
        offs_n = cur_n + offs_n0
        mask_n = offs_n < end_n

        # Coalesced uint8 load of packed K: [BLOCK_N, 128] + scales [BLOCK_N, 4]
        kp = tl.load(Kp_ptr + kv_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        ks = tl.load(Ks_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        k_lo = ((kp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks
        k_hi = (((kp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks

        # Tensor Core QK^T: [16, 128] x [128, BLOCK_N] -> [16, BLOCK_N] fp32
        qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_lo = acc_lo * alpha[:, None]
        acc_hi = acc_hi * alpha[:, None]

        # Coalesced uint8 load of packed V: [BLOCK_N, 128] + scales [BLOCK_N, 4]
        vp = tl.load(Vp_ptr + kv_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        vs = tl.load(Vs_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        v_lo = ((vp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs
        v_hi = (((vp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs

        p_bf = p.to(tl.bfloat16)
        acc_lo += tl.dot(p_bf, v_lo)
        acc_hi += tl.dot(p_bf, v_hi)
        m_i = m_ij

    # Normalize this split's partial output & store log-sum-exp
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    acc_lo = acc_lo / safe_l[:, None]
    acc_hi = acc_hi / safe_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(safe_l), -float("inf"))

    p_base = b * stride_pb + g * stride_pg + sp * stride_pp
    l_base = b * stride_lb + g * stride_lg + sp * stride_lp
    tl.store(Part_lo_ptr + p_base + offs_m[:, None] * stride_ph + offs_d[None, :] * stride_pd, acc_lo, mask=mask_m[:, None])
    tl.store(Part_hi_ptr + p_base + offs_m[:, None] * stride_ph + offs_d[None, :] * stride_pd, acc_hi, mask=mask_m[:, None])
    tl.store(Lse_ptr + l_base + offs_m * stride_lh, lse, mask=mask_m)


@triton.jit
def _splitk_reduce_stage2(
    Part_lo_ptr, Part_hi_ptr, Lse_ptr,
    Out_lo_ptr, Out_hi_ptr,
    stride_pr, stride_pp, stride_pd,
    stride_lr, stride_lp,
    stride_or, stride_od,
    NUM_SPLITS: tl.constexpr,
    D_HALF: tl.constexpr,
):
    # Grid: (TOTAL_ROWS,) where TOTAL_ROWS = B * H_total
    row = tl.program_id(0)
    offs_sp = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, D_HALF)

    lse = tl.load(Lse_ptr + row * stride_lr + offs_sp * stride_lp)  # [NUM_SPLITS]
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    w = w / tl.sum(w, axis=0)  # [NUM_SPLITS]

    plo = tl.load(Part_lo_ptr + row * stride_pr + offs_sp[:, None] * stride_pp + offs_d[None, :] * stride_pd)
    phi = tl.load(Part_hi_ptr + row * stride_pr + offs_sp[:, None] * stride_pp + offs_d[None, :] * stride_pd)
    olo = tl.sum(plo * w[:, None], axis=0)
    ohi = tl.sum(phi * w[:, None], axis=0)

    tl.store(Out_lo_ptr + row * stride_or + offs_d * stride_od, olo.to(tl.bfloat16))
    tl.store(Out_hi_ptr + row * stride_or + offs_d * stride_od, ohi.to(tl.bfloat16))


def _choose_splits(B: int, S: int, groups: int = 2) -> int:
    # Target >= 128-256 thread blocks on Blackwell (188 SMs) while keeping >= 256 tokens/split
    max_sp = max(1, S // 256)
    want = max(1, 256 // max(1, B * groups))
    sp = min(max_sp, want, 128)
    # Round down to power of 2 for Triton reduction arange
    p = 1
    while p * 2 <= sp:
        p *= 2
    return p


def triton_int4_gqa_decode(q_lo, q_hi, kp, ks, vp, vs, sm_scale=None, num_splits=None, scratch=None):
    """Fused INT4 GQA decode: q_lo/q_hi [B, 2, 8, 128], kp/vp [B, 2, S, 128] u8, ks/vs [B, 2, S, 4] bf16.
    Returns (o_lo, o_hi) each [B, 2, 8, 128] bf16.
    """
    B, G, H, D_half = q_lo.shape
    S = kp.shape[2]
    assert G == 2 and H == 8 and D_half == 128
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    if num_splits is None:
        num_splits = _choose_splits(B, S, groups=2)

    key = ("gqa", B, num_splits)
    if scratch is not None and key in scratch:
        part_lo, part_hi, lse, o_lo, o_hi = scratch[key]
    else:
        part_lo = torch.empty((B, 2, num_splits, 8, 128), dtype=torch.float32, device=q_lo.device)
        part_hi = torch.empty((B, 2, num_splits, 8, 128), dtype=torch.float32, device=q_lo.device)
        lse = torch.empty((B, 2, num_splits, 8), dtype=torch.float32, device=q_lo.device)
        o_lo = torch.empty((B * 16, 128), dtype=torch.bfloat16, device=q_lo.device)
        o_hi = torch.empty((B * 16, 128), dtype=torch.bfloat16, device=q_lo.device)
        if scratch is not None:
            scratch[key] = (part_lo, part_hi, lse, o_lo, o_hi)

    _int4_gqa_splitk_stage1[(B * 2, num_splits)](
        q_lo, q_hi, kp, ks, vp, vs, part_lo, part_hi, lse,
        q_lo.stride(0), q_lo.stride(1), q_lo.stride(2), q_lo.stride(3),
        kp.stride(0), kp.stride(1), kp.stride(2), kp.stride(3),
        ks.stride(0), ks.stride(1), ks.stride(2), ks.stride(3),
        part_lo.stride(0), part_lo.stride(1), part_lo.stride(2), part_lo.stride(3), part_lo.stride(4),
        lse.stride(0), lse.stride(1), lse.stride(2), lse.stride(3),
        S, sm_scale,
        NUM_SPLITS=num_splits,
    )

    p_lo_r = part_lo.transpose(2, 3).reshape(B * 16, num_splits, 128)
    p_hi_r = part_hi.transpose(2, 3).reshape(B * 16, num_splits, 128)
    lse_r = lse.transpose(2, 3).reshape(B * 16, num_splits)

    _splitk_reduce_stage2[(B * 16,)](
        p_lo_r, p_hi_r, lse_r, o_lo, o_hi,
        p_lo_r.stride(0), p_lo_r.stride(1), p_lo_r.stride(2),
        lse_r.stride(0), lse_r.stride(1),
        o_lo.stride(0), o_lo.stride(1),
        NUM_SPLITS=num_splits, D_HALF=128, num_warps=4,
    )
    return o_lo.view(B, 2, 8, 128), o_hi.view(B, 2, 8, 128)


# =============================================================================
# 3. KERNEL B: FUSED PAIRED 2-LAYER ABSORBED X-MLA INT4 FLASH-DECODING (15.06x REAL VRAM!)
#    Reads ONE anchor's r=512 INT4 latent (256 K + 256 V) ONCE from HBM to serve BOTH
#    anchor layer L AND skipped layer L+4 (32 query heads at once -> native M=32 Tensor Core MMA!)
# =============================================================================

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=3),
    ],
    key=["S", "NUM_SPLITS"],
)
@triton.jit
def _xmla_paired_int4_stage1(
    Q_lo_ptr, Q_hi_ptr,          # [B, 32, 128] bf16 (16 heads layer L + 16 heads layer L+4, absorbed!)
    Zkp_ptr, Zks_ptr,            # [B, S, 128] uint8, [B, S, 4] bf16  (256-dim K latent packed!)
    Zvp_ptr, Zvs_ptr,            # [B, S, 128] uint8, [B, S, 4] bf16  (256-dim V latent packed!)
    Part_lo_ptr, Part_hi_ptr,    # [B, NUM_SPLITS, 32, 128] fp32
    Lse_ptr,                     # [B, NUM_SPLITS, 32] fp32
    stride_qb, stride_qh, stride_qd,
    stride_zb, stride_zs, stride_zd,
    stride_sb, stride_ss, stride_sd,
    stride_pb, stride_pp, stride_ph, stride_pd,
    stride_lb, stride_lp, stride_lh,
    S,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid: (B, NUM_SPLITS) — ALL 32 heads (both layer L and layer L+4!) share ONE single HBM read of Z!
    b = tl.program_id(0)
    sp = tl.program_id(1)

    offs_m = tl.arange(0, 32)
    offs_d = tl.arange(0, 128)
    offs_sc = offs_d // 32

    q_base = b * stride_qb
    q_lo = tl.load(Q_lo_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.bfloat16)
    q_hi = tl.load(Q_hi_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.bfloat16)

    chunk = tl.cdiv(S, NUM_SPLITS)
    start_n = sp * chunk
    end_n = tl.minimum(start_n + chunk, S)

    m_i = tl.full([32], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([32], dtype=tl.float32)
    acc_lo = tl.zeros([32, 128], dtype=tl.float32)
    acc_hi = tl.zeros([32, 128], dtype=tl.float32)

    z_base = b * stride_zb
    sc_base = b * stride_sb
    offs_n0 = tl.arange(0, BLOCK_N)

    for cur_n in range(start_n, end_n, BLOCK_N):
        offs_n = cur_n + offs_n0
        mask_n = offs_n < end_n

        # Single coalesced load of 256-dim K-latent (128 bytes/tok!) -> serves BOTH layers L & L+4!
        kp = tl.load(Zkp_ptr + z_base + offs_n[:, None] * stride_zs + offs_d[None, :] * stride_zd, mask=mask_n[:, None], other=8)
        ks = tl.load(Zks_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        k_lo = ((kp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks
        k_hi = (((kp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks

        # Tensor Core [32, 128] x [128, BLOCK_N] -> [32, BLOCK_N] fp32
        qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_lo = acc_lo * alpha[:, None]
        acc_hi = acc_hi * alpha[:, None]

        # Single coalesced load of 256-dim V-latent (128 bytes/tok!) -> serves BOTH layers L & L+4!
        vp = tl.load(Zvp_ptr + z_base + offs_n[:, None] * stride_zs + offs_d[None, :] * stride_zd, mask=mask_n[:, None], other=8)
        vs = tl.load(Zvs_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        v_lo = ((vp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs
        v_hi = (((vp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs

        p_bf = p.to(tl.bfloat16)
        acc_lo += tl.dot(p_bf, v_lo)
        acc_hi += tl.dot(p_bf, v_hi)
        m_i = m_ij

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    acc_lo = acc_lo / safe_l[:, None]
    acc_hi = acc_hi / safe_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(safe_l), -float("inf"))

    p_base = b * stride_pb + sp * stride_pp
    l_base = b * stride_lb + sp * stride_lp
    tl.store(Part_lo_ptr + p_base + offs_m[:, None] * stride_ph + offs_d[None, :] * stride_pd, acc_lo)
    tl.store(Part_hi_ptr + p_base + offs_m[:, None] * stride_ph + offs_d[None, :] * stride_pd, acc_hi)
    tl.store(Lse_ptr + l_base + offs_m * stride_lh, lse)


def triton_xmla_paired_int4_decode(
    q_pair_lo, q_pair_hi,   # [B, 32, 128] bf16 (absorbed Q for anchor layer L + skipped layer L+4)
    zkp, zks,               # [B, S, 128] uint8, [B, S, 4] bf16
    zvp, zvs,               # [B, S, 128] uint8, [B, S, 4] bf16
    wv_lo=None, wv_hi=None, # optional O(1) V-absorption [32, 128, 256] bf16 -> returns [B, 32, 256] bf16!
    sm_scale=None,
    num_splits=None,
    scratch=None,
):
    """Fused paired 2-layer absorbed X-MLA INT4 decode (15.06x real VRAM)."""
    B, H, D_half = q_pair_lo.shape
    S = zkp.shape[1]
    assert H == 32 and D_half == 128
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    if num_splits is None:
        num_splits = _choose_splits(B, S, groups=1)

    key = ("xmla", B, num_splits)
    if scratch is not None and key in scratch:
        part_lo, part_hi, lse, o_lo, o_hi = scratch[key]
    else:
        part_lo = torch.empty((B, num_splits, 32, 128), dtype=torch.float32, device=q_pair_lo.device)
        part_hi = torch.empty((B, num_splits, 32, 128), dtype=torch.float32, device=q_pair_lo.device)
        lse = torch.empty((B, num_splits, 32), dtype=torch.float32, device=q_pair_lo.device)
        o_lo = torch.empty((B * 32, 128), dtype=torch.bfloat16, device=q_pair_lo.device)
        o_hi = torch.empty((B * 32, 128), dtype=torch.bfloat16, device=q_pair_lo.device)
        if scratch is not None:
            scratch[key] = (part_lo, part_hi, lse, o_lo, o_hi)

    _xmla_paired_int4_stage1[(B, num_splits)](
        q_pair_lo, q_pair_hi, zkp, zks, zvp, zvs, part_lo, part_hi, lse,
        q_pair_lo.stride(0), q_pair_lo.stride(1), q_pair_lo.stride(2),
        zkp.stride(0), zkp.stride(1), zkp.stride(2),
        zks.stride(0), zks.stride(1), zks.stride(2),
        part_lo.stride(0), part_lo.stride(1), part_lo.stride(2), part_lo.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        S, sm_scale,
        NUM_SPLITS=num_splits,
    )

    p_lo_r = part_lo.transpose(1, 2).reshape(B * 32, num_splits, 128)
    p_hi_r = part_hi.transpose(1, 2).reshape(B * 32, num_splits, 128)
    lse_r = lse.transpose(1, 2).reshape(B * 32, num_splits)

    _splitk_reduce_stage2[(B * 32,)](
        p_lo_r, p_hi_r, lse_r, o_lo, o_hi,
        p_lo_r.stride(0), p_lo_r.stride(1), p_lo_r.stride(2),
        lse_r.stride(0), lse_r.stride(1),
        o_lo.stride(0), o_lo.stride(1),
        NUM_SPLITS=num_splits, D_HALF=128, num_warps=4,
    )
    o_lo_v = o_lo.view(B, 32, 128)
    o_hi_v = o_hi.view(B, 32, 128)
    if wv_lo is not None and wv_hi is not None:
        # O(1) in S: project latent output back to 256-dim head outputs for both layers!
        return torch.einsum("bhd,hdo->bho", o_lo_v, wv_lo) + torch.einsum("bhd,hdo->bho", o_hi_v, wv_hi)
    return o_lo_v, o_hi_v


# =============================================================================
# 4. KERNEL C: FUSED PAIRED 2-LAYER ABSORBED KV-SHARE INT4 FLASH-DECODING (7.53x REAL VRAM!)
#    Reads ONE anchor's 1024-dim packed INT4 cache (512 K + 512 V = 544 B/tok) ONCE from HBM
#    to serve BOTH anchor layer L (native GQA) AND skipped layer L+4 (absorbed over 1024 dims)!
# =============================================================================

@triton.jit
def _kvshare_paired_int4_stage1(
    Qa_lo_ptr, Qa_hi_ptr,        # [B, 16, 128] bf16 (anchor layer L: heads 0..7 -> kv0, heads 8..15 -> kv1)
    Qb_klo_ptr, Qb_khi_ptr,      # [B, 16, 256] bf16 (skipped layer L+4 absorbed Q over K_anchor 512 dims)
    Qb_vlo_ptr, Qb_vhi_ptr,      # [B, 16, 256] bf16 (skipped layer L+4 absorbed Q over V_anchor 512 dims)
    Kp_ptr, Ks_ptr,              # [B, S, 256] uint8, [B, S, 8] bf16  (512-dim K_anchor packed!)
    Vp_ptr, Vs_ptr,              # [B, S, 256] uint8, [B, S, 8] bf16  (512-dim V_anchor packed!)
    Pa_lo_ptr, Pa_hi_ptr,        # [B, NUM_SPLITS, 16, 128] fp32  (anchor layer output)
    Lsea_ptr,                    # [B, NUM_SPLITS, 16] fp32
    Pb_klo_ptr, Pb_khi_ptr,      # [B, NUM_SPLITS, 16, 256] fp32  (skipped layer latent output on K_anchor)
    Pb_vlo_ptr, Pb_vhi_ptr,      # [B, NUM_SPLITS, 16, 256] fp32  (skipped layer latent output on V_anchor)
    Lseb_ptr,                    # [B, NUM_SPLITS, 16] fp32
    stride_qab, stride_qah, stride_qad,
    stride_qbb, stride_qbh, stride_qbd,
    stride_kb, stride_ks, stride_kd,
    stride_sb, stride_ss, stride_sd,
    stride_pab, stride_pap, stride_pah, stride_pad,
    stride_pbb, stride_pbp, stride_pbh, stride_pbd,
    stride_lb, stride_lp, stride_lh,
    S,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid: (B, NUM_SPLITS) — reads K_anchor (256B) + V_anchor (256B) ONCE per token for BOTH layers L & L+4!
    b = tl.program_id(0)
    sp = tl.program_id(1)

    offs_h = tl.arange(0, 16)
    offs_128 = tl.arange(0, 128)
    offs_256 = tl.arange(0, 256)
    offs_sc1 = offs_128 // 32       # [0..3] for head 0
    offs_sc2 = 4 + (offs_128 // 32) # [4..7] for head 1
    offs_sc256 = offs_256 // 32     # [0..7]

    # Load queries once into registers
    qa_base = b * stride_qab
    qa_lo = tl.load(Qa_lo_ptr + qa_base + offs_h[:, None] * stride_qah + offs_128[None, :] * stride_qad).to(tl.bfloat16)
    qa_hi = tl.load(Qa_hi_ptr + qa_base + offs_h[:, None] * stride_qah + offs_128[None, :] * stride_qad).to(tl.bfloat16)
    is_kv0 = offs_h < 8

    qb_base = b * stride_qbb
    qb_klo = tl.load(Qb_klo_ptr + qb_base + offs_h[:, None] * stride_qbh + offs_256[None, :] * stride_qbd).to(tl.bfloat16)
    qb_khi = tl.load(Qb_khi_ptr + qb_base + offs_h[:, None] * stride_qbh + offs_256[None, :] * stride_qbd).to(tl.bfloat16)
    qb_vlo = tl.load(Qb_vlo_ptr + qb_base + offs_h[:, None] * stride_qbh + offs_256[None, :] * stride_qbd).to(tl.bfloat16)
    qb_vhi = tl.load(Qb_vhi_ptr + qb_base + offs_h[:, None] * stride_qbh + offs_256[None, :] * stride_qbd).to(tl.bfloat16)

    chunk = tl.cdiv(S, NUM_SPLITS)
    start_n = sp * chunk
    end_n = tl.minimum(start_n + chunk, S)

    ma = tl.full([16], -float("inf"), dtype=tl.float32)
    la = tl.zeros([16], dtype=tl.float32)
    acca_lo = tl.zeros([16, 128], dtype=tl.float32)
    acca_hi = tl.zeros([16, 128], dtype=tl.float32)

    mb = tl.full([16], -float("inf"), dtype=tl.float32)
    lb = tl.zeros([16], dtype=tl.float32)
    accb_klo = tl.zeros([16, 256], dtype=tl.float32)
    accb_khi = tl.zeros([16, 256], dtype=tl.float32)
    accb_vlo = tl.zeros([16, 256], dtype=tl.float32)
    accb_vhi = tl.zeros([16, 256], dtype=tl.float32)

    kv_base = b * stride_kb
    sc_base = b * stride_sb
    offs_n0 = tl.arange(0, BLOCK_N)

    for cur_n in range(start_n, end_n, BLOCK_N):
        offs_n = cur_n + offs_n0
        mask_n = offs_n < end_n

        # Load FULL 512-dim K_anchor (256 uint8 bytes) & 512-dim V_anchor (256 uint8 bytes) ONCE!
        kp = tl.load(Kp_ptr + kv_base + offs_n[:, None] * stride_ks + offs_256[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        ks = tl.load(Ks_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc256[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_lo_256 = ((kp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks
        k_hi_256 = (((kp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks

        vp = tl.load(Vp_ptr + kv_base + offs_n[:, None] * stride_ks + offs_256[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        vs = tl.load(Vs_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc256[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_lo_256 = ((vp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs
        v_hi_256 = (((vp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs

        # --- Skipped layer L+4 (absorbed over 1024 dims of KV_anchor!) ---
        qkb = (
            tl.dot(qb_klo, tl.trans(k_lo_256)) + tl.dot(qb_khi, tl.trans(k_hi_256))
            + tl.dot(qb_vlo, tl.trans(v_lo_256)) + tl.dot(qb_vhi, tl.trans(v_hi_256))
        ) * sm_scale
        qkb = tl.where(mask_n[None, :], qkb, -float("inf"))
        mb_new = tl.maximum(mb, tl.max(qkb, axis=1))
        ab = tl.exp(mb - mb_new)
        pb = tl.exp(qkb - mb_new[:, None])
        lb = lb * ab + tl.sum(pb, axis=1)
        pb_bf = pb.to(tl.bfloat16)
        accb_klo = accb_klo * ab[:, None] + tl.dot(pb_bf, k_lo_256)
        accb_khi = accb_khi * ab[:, None] + tl.dot(pb_bf, k_hi_256)
        accb_vlo = accb_vlo * ab[:, None] + tl.dot(pb_bf, v_lo_256)
        accb_vhi = accb_vhi * ab[:, None] + tl.dot(pb_bf, v_hi_256)
        mb = mb_new

        # --- Anchor layer L (native GQA: heads 0..7 use kv0 [0:128], heads 8..15 use kv1 [128:256]) ---
        # Load/slice kv0 and kv1 from registers via masked dot? Simple: load head0/head1 cleanly via pointer (in L1 cache!)
        kp0 = tl.load(Kp_ptr + kv_base + offs_n[:, None] * stride_ks + offs_128[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        ks0 = tl.load(Ks_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc1[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        kp1 = tl.load(Kp_ptr + kv_base + offs_n[:, None] * stride_ks + (128 + offs_128)[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        ks1 = tl.load(Ks_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc2[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        qk0 = tl.dot(qa_lo, tl.trans(((kp0 & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks0)) + tl.dot(qa_hi, tl.trans((((kp0 >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks0))
        qk1 = tl.dot(qa_lo, tl.trans(((kp1 & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks1)) + tl.dot(qa_hi, tl.trans((((kp1 >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks1))
        qka = tl.where(is_kv0[:, None], qk0, qk1) * sm_scale
        qka = tl.where(mask_n[None, :], qka, -float("inf"))
        ma_new = tl.maximum(ma, tl.max(qka, axis=1))
        aa = tl.exp(ma - ma_new)
        pa = tl.exp(qka - ma_new[:, None])
        la = la * aa + tl.sum(pa, axis=1)
        pa_bf = pa.to(tl.bfloat16)

        vp0 = tl.load(Vp_ptr + kv_base + offs_n[:, None] * stride_ks + offs_128[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        vs0 = tl.load(Vs_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc1[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        vp1 = tl.load(Vp_ptr + kv_base + offs_n[:, None] * stride_ks + (128 + offs_128)[None, :] * stride_kd, mask=mask_n[:, None], other=8)
        vs1 = tl.load(Vs_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc2[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        o0_lo = tl.dot(pa_bf, ((vp0 & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs0)
        o0_hi = tl.dot(pa_bf, (((vp0 >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs0)
        o1_lo = tl.dot(pa_bf, ((vp1 & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs1)
        o1_hi = tl.dot(pa_bf, (((vp1 >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs1)
        acca_lo = acca_lo * aa[:, None] + tl.where(is_kv0[:, None], o0_lo, o1_lo)
        acca_hi = acca_hi * aa[:, None] + tl.where(is_kv0[:, None], o0_hi, o1_hi)
        ma = ma_new

    safe_la = tl.where(la > 0.0, la, 1.0)
    safe_lb = tl.where(lb > 0.0, lb, 1.0)
    pa_base = b * stride_pab + sp * stride_pap
    pb_base = b * stride_pbb + sp * stride_pbp
    l_base = b * stride_lb + sp * stride_lp

    tl.store(Pa_lo_ptr + pa_base + offs_h[:, None] * stride_pah + offs_128[None, :] * stride_pad, acca_lo / safe_la[:, None])
    tl.store(Pa_hi_ptr + pa_base + offs_h[:, None] * stride_pah + offs_128[None, :] * stride_pad, acca_hi / safe_la[:, None])
    tl.store(Lsea_ptr + l_base + offs_h * stride_lh, tl.where(la > 0.0, ma + tl.log(safe_la), -float("inf")))

    tl.store(Pb_klo_ptr + pb_base + offs_h[:, None] * stride_pbh + offs_256[None, :] * stride_pbd, accb_klo / safe_lb[:, None])
    tl.store(Pb_khi_ptr + pb_base + offs_h[:, None] * stride_pbh + offs_256[None, :] * stride_pbd, accb_khi / safe_lb[:, None])
    tl.store(Pb_vlo_ptr + pb_base + offs_h[:, None] * stride_pbh + offs_256[None, :] * stride_pbd, accb_vlo / safe_lb[:, None])
    tl.store(Pb_vhi_ptr + pb_base + offs_h[:, None] * stride_pbh + offs_256[None, :] * stride_pbd, accb_vhi / safe_lb[:, None])
    tl.store(Lseb_ptr + l_base + offs_h * stride_lh, tl.where(lb > 0.0, mb + tl.log(safe_lb), -float("inf")))


def triton_kvshare_paired_int4_decode(
    qa_lo, qa_hi,             # [B, 16, 128] bf16
    qb_klo, qb_khi,           # [B, 16, 256] bf16
    qb_vlo, qb_vhi,           # [B, 16, 256] bf16
    kp, ks, vp, vs,           # [B, S, 256] u8, [B, S, 8] bf16
    wb_klo=None, wb_khi=None, # optional O(1) V-absorption for skipped layer [16, 256, 256] bf16
    wb_vlo=None, wb_vhi=None,
    sm_scale=None,
    num_splits=None,
    scratch=None,
):
    """Fused paired 2-layer kv_share INT4 decode (7.53x real VRAM, single HBM pass per anchor pair)."""
    B = qa_lo.shape[0]
    S = kp.shape[1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    if num_splits is None:
        num_splits = _choose_splits(B, S, groups=1)

    key = ("kvshare", B, num_splits)
    if scratch is not None and key in scratch:
        pa_lo, pa_hi, lsea, pb_klo, pb_khi, pb_vlo, pb_vhi, lseb = scratch[key]
    else:
        pa_lo = torch.empty((B, num_splits, 16, 128), dtype=torch.float32, device=qa_lo.device)
        pa_hi = torch.empty((B, num_splits, 16, 128), dtype=torch.float32, device=qa_lo.device)
        lsea = torch.empty((B, num_splits, 16), dtype=torch.float32, device=qa_lo.device)
        pb_klo = torch.empty((B, num_splits, 16, 256), dtype=torch.float32, device=qa_lo.device)
        pb_khi = torch.empty((B, num_splits, 16, 256), dtype=torch.float32, device=qa_lo.device)
        pb_vlo = torch.empty((B, num_splits, 16, 256), dtype=torch.float32, device=qa_lo.device)
        pb_vhi = torch.empty((B, num_splits, 16, 256), dtype=torch.float32, device=qa_lo.device)
        lseb = torch.empty((B, num_splits, 16), dtype=torch.float32, device=qa_lo.device)
        if scratch is not None:
            scratch[key] = (pa_lo, pa_hi, lsea, pb_klo, pb_khi, pb_vlo, pb_vhi, lseb)

    _kvshare_paired_int4_stage1[(B, num_splits)](
        qa_lo, qa_hi, qb_klo, qb_khi, qb_vlo, qb_vhi,
        kp, ks, vp, vs,
        pa_lo, pa_hi, lsea, pb_klo, pb_khi, pb_vlo, pb_vhi, lseb,
        qa_lo.stride(0), qa_lo.stride(1), qa_lo.stride(2),
        qb_klo.stride(0), qb_klo.stride(1), qb_klo.stride(2),
        kp.stride(0), kp.stride(1), kp.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        pa_lo.stride(0), pa_lo.stride(1), pa_lo.stride(2), pa_lo.stride(3),
        pb_klo.stride(0), pb_klo.stride(1), pb_klo.stride(2), pb_klo.stride(3),
        lsea.stride(0), lsea.stride(1), lsea.stride(2),
        S, sm_scale,
        NUM_SPLITS=num_splits, BLOCK_N=32, num_warps=4, num_stages=1,
    )

    # Fast PyTorch/Triton Stage-2 reduction over num_splits
    wa = torch.softmax(lsea, dim=1)  # [B, sp, 16]
    oa_lo = torch.einsum("bsh,bshd->bhd", wa, pa_lo).to(torch.bfloat16)
    oa_hi = torch.einsum("bsh,bshd->bhd", wa, pa_hi).to(torch.bfloat16)

    wb = torch.softmax(lseb, dim=1)
    ob_klo = torch.einsum("bsh,bshd->bhd", wb, pb_klo).to(torch.bfloat16)
    ob_khi = torch.einsum("bsh,bshd->bhd", wb, pb_khi).to(torch.bfloat16)
    ob_vlo = torch.einsum("bsh,bshd->bhd", wb, pb_vlo).to(torch.bfloat16)
    ob_vhi = torch.einsum("bsh,bshd->bhd", wb, pb_vhi).to(torch.bfloat16)

    if wb_klo is not None:
        ob = (
            torch.einsum("bhd,hdo->bho", ob_klo, wb_klo)
            + torch.einsum("bhd,hdo->bho", ob_khi, wb_khi)
            + torch.einsum("bhd,hdo->bho", ob_vlo, wb_vlo)
            + torch.einsum("bhd,hdo->bho", ob_vhi, wb_vhi)
        )
        return (oa_lo, oa_hi), ob
    return (oa_lo, oa_hi), (ob_klo, ob_khi, ob_vlo, ob_vhi)


# =============================================================================
# 5. KERNEL D: PRODUCTION-EXACT DECOUPLED 64-DIM ROPE + ABSORBED X-MLA INT4 (10.04x REAL VRAM!)
#    Matches Qwen4's exact partial_rotary_factor=0.25 (64 RoPE dims + 192 NoPE dims, 2 KV heads/layer):
#      - 192 NoPE dims of K & 256 dims of V are 100% linearly absorbed in O(1) via shared anchor latent (272 B/tok/pair)
#      - 64 post-RoPE dims of K for ALL 4 KV heads (2 in layer L + 2 in layer L+4) are stored packed in INT4 (136 B/tok/pair)
#      - Total real physical VRAM = 408 B/tok/pair x 5 pairs = 2,040 B/tok (10.04x real VRAM, 1M toks = 1.99 GB!)
#      - Uses a block-diagonal [32, 128] query layout for zero-branch, coalesced Tensor Core tl.dot across all 4 KV groups!
# =============================================================================

def pack_q_rope_blockdiag(q_rope: torch.Tensor):
    """Pack post-RoPE query [B, 32, 64] (4 GQA groups of 8 heads each) into block-diagonal (qr_lo, qr_hi) [B, 32, 128]."""
    B, H, D = q_rope.shape
    assert H == 32 and D == 64
    qr_lo = torch.zeros((B, 32, 128), dtype=q_rope.dtype, device=q_rope.device)
    qr_hi = torch.zeros((B, 32, 128), dtype=q_rope.dtype, device=q_rope.device)
    for g in range(4):
        qr_lo[:, g * 8 : (g + 1) * 8, g * 32 : (g + 1) * 32] = q_rope[:, g * 8 : (g + 1) * 8, :32]
        qr_hi[:, g * 8 : (g + 1) * 8, g * 32 : (g + 1) * 32] = q_rope[:, g * 8 : (g + 1) * 8, 32:]
    return qr_lo.contiguous(), qr_hi.contiguous()


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["S", "NUM_SPLITS"],
)
@triton.jit
def _xmla_rope_paired_int4_stage1(
    Qn_lo_ptr, Qn_hi_ptr,        # [B, 32, 128] bf16 (O(1) absorbed NoPE query for both layers L & L+4)
    Qr_lo_ptr, Qr_hi_ptr,        # [B, 32, 128] bf16 (block-diagonal post-RoPE 64-dim query for 4 KV groups)
    Zkp_ptr, Zks_ptr,            # [B, S, 128] uint8, [B, S, 4] bf16 (256-dim NoPE K-latent packed!)
    Krp_ptr, Krs_ptr,            # [B, S, 128] uint8, [B, S, 4] bf16 (4 KV-heads x 64-dim post-RoPE K packed!)
    Zvp_ptr, Zvs_ptr,            # [B, S, 128] uint8, [B, S, 4] bf16 (256-dim V-latent packed!)
    Part_lo_ptr, Part_hi_ptr,    # [B, NUM_SPLITS, 32, 128] fp32
    Lse_ptr,                     # [B, NUM_SPLITS, 32] fp32
    stride_qb, stride_qh, stride_qd,
    stride_zb, stride_zs, stride_zd,
    stride_sb, stride_ss, stride_sd,
    stride_pb, stride_pp, stride_ph, stride_pd,
    stride_lb, stride_lp, stride_lh,
    S,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)

    offs_m = tl.arange(0, 32)
    offs_d = tl.arange(0, 128)
    offs_sc = offs_d // 32

    q_base = b * stride_qb
    qn_lo = tl.load(Qn_lo_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.bfloat16)
    qn_hi = tl.load(Qn_hi_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.bfloat16)
    qr_lo = tl.load(Qr_lo_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.bfloat16)
    qr_hi = tl.load(Qr_hi_ptr + q_base + offs_m[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.bfloat16)

    chunk = tl.cdiv(S, NUM_SPLITS)
    start_n = sp * chunk
    end_n = tl.minimum(start_n + chunk, S)

    m_i = tl.full([32], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([32], dtype=tl.float32)
    acc_lo = tl.zeros([32, 128], dtype=tl.float32)
    acc_hi = tl.zeros([32, 128], dtype=tl.float32)

    z_base = b * stride_zb
    sc_base = b * stride_sb
    offs_n0 = tl.arange(0, BLOCK_N)

    for cur_n in range(start_n, end_n, BLOCK_N):
        offs_n = cur_n + offs_n0
        mask_n = offs_n < end_n

        # 1. Absorbed 75%-NoPE K-latent (136 B/tok)
        kp = tl.load(Zkp_ptr + z_base + offs_n[:, None] * stride_zs + offs_d[None, :] * stride_zd, mask=mask_n[:, None], other=8)
        ks = tl.load(Zks_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_lo = ((kp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks
        k_hi = (((kp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * ks

        # 2. Exact per-layer 25%-RoPE K across all 4 KV heads (136 B/tok)
        rp = tl.load(Krp_ptr + z_base + offs_n[:, None] * stride_zs + offs_d[None, :] * stride_zd, mask=mask_n[:, None], other=8)
        rs = tl.load(Krs_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        r_lo = ((rp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * rs
        r_hi = (((rp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * rs

        qk = (
            tl.dot(qn_lo, tl.trans(k_lo)) + tl.dot(qn_hi, tl.trans(k_hi))
            + tl.dot(qr_lo, tl.trans(r_lo)) + tl.dot(qr_hi, tl.trans(r_hi))
        ) * sm_scale
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_lo = acc_lo * alpha[:, None]
        acc_hi = acc_hi * alpha[:, None]

        # 3. Absorbed 100% V-latent (136 B/tok)
        vp = tl.load(Zvp_ptr + z_base + offs_n[:, None] * stride_zs + offs_d[None, :] * stride_zd, mask=mask_n[:, None], other=8)
        vs = tl.load(Zvs_ptr + sc_base + offs_n[:, None] * stride_ss + offs_sc[None, :] * stride_sd, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_lo = ((vp & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs
        v_hi = (((vp >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * vs

        p_bf = p.to(tl.bfloat16)
        acc_lo += tl.dot(p_bf, v_lo)
        acc_hi += tl.dot(p_bf, v_hi)
        m_i = m_ij

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    acc_lo = acc_lo / safe_l[:, None]
    acc_hi = acc_hi / safe_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(safe_l), -float("inf"))

    p_base = b * stride_pb + sp * stride_pp
    l_base = b * stride_lb + sp * stride_lp
    tl.store(Part_lo_ptr + p_base + offs_m[:, None] * stride_ph + offs_d[None, :] * stride_pd, acc_lo)
    tl.store(Part_hi_ptr + p_base + offs_m[:, None] * stride_ph + offs_d[None, :] * stride_pd, acc_hi)
    tl.store(Lse_ptr + l_base + offs_m * stride_lh, lse)


def triton_xmla_rope_paired_int4_decode(
    qn_lo, qn_hi,             # [B, 32, 128] bf16 (O(1) absorbed NoPE query for L & L+4)
    qr_lo, qr_hi,             # [B, 32, 128] bf16 (block-diagonal post-RoPE query from pack_q_rope_blockdiag)
    zkp, zks,                 # [B, S, 128] uint8, [B, S, 4] bf16 (shared 256-dim NoPE K-latent)
    krp, krs,                 # [B, S, 128] uint8, [B, S, 4] bf16 (4 KV-heads x 64-dim post-RoPE K)
    zvp, zvs,                 # [B, S, 128] uint8, [B, S, 4] bf16 (shared 256-dim V-latent)
    wv_lo=None, wv_hi=None,   # optional O(1) V-absorption [32, 128, 256] bf16 -> returns [B, 32, 256] bf16
    sm_scale=None,
    num_splits=None,
    scratch=None,
):
    """Production-exact Qwen4 partial-RoPE (25% RoPE + 75% absorbed NoPE + 100% absorbed V) paired INT4 decode (10.04x real VRAM)."""
    B, H, D_half = qn_lo.shape
    S = zkp.shape[1]
    assert H == 32 and D_half == 128
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    if num_splits is None:
        num_splits = _choose_splits(B, S, groups=1)

    key = ("xmla_rope", B, num_splits)
    if scratch is not None and key in scratch:
        part_lo, part_hi, lse, o_lo, o_hi = scratch[key]
    else:
        part_lo = torch.empty((B, num_splits, 32, 128), dtype=torch.float32, device=qn_lo.device)
        part_hi = torch.empty((B, num_splits, 32, 128), dtype=torch.float32, device=qn_lo.device)
        lse = torch.empty((B, num_splits, 32), dtype=torch.float32, device=qn_lo.device)
        o_lo = torch.empty((B * 32, 128), dtype=torch.bfloat16, device=qn_lo.device)
        o_hi = torch.empty((B * 32, 128), dtype=torch.bfloat16, device=qn_lo.device)
        if scratch is not None:
            scratch[key] = (part_lo, part_hi, lse, o_lo, o_hi)

    _xmla_rope_paired_int4_stage1[(B, num_splits)](
        qn_lo, qn_hi, qr_lo, qr_hi, zkp, zks, krp, krs, zvp, zvs, part_lo, part_hi, lse,
        qn_lo.stride(0), qn_lo.stride(1), qn_lo.stride(2),
        zkp.stride(0), zkp.stride(1), zkp.stride(2),
        zks.stride(0), zks.stride(1), zks.stride(2),
        part_lo.stride(0), part_lo.stride(1), part_lo.stride(2), part_lo.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        S, sm_scale,
        NUM_SPLITS=num_splits,
    )

    p_lo_r = part_lo.transpose(1, 2).reshape(B * 32, num_splits, 128)
    p_hi_r = part_hi.transpose(1, 2).reshape(B * 32, num_splits, 128)
    lse_r = lse.transpose(1, 2).reshape(B * 32, num_splits)

    _splitk_reduce_stage2[(B * 32,)](
        p_lo_r, p_hi_r, lse_r, o_lo, o_hi,
        p_lo_r.stride(0), p_lo_r.stride(1), p_lo_r.stride(2),
        lse_r.stride(0), lse_r.stride(1),
        o_lo.stride(0), o_lo.stride(1),
        NUM_SPLITS=num_splits, D_HALF=128, num_warps=4,
    )
    o_lo_v = o_lo.view(B, 32, 128)
    o_hi_v = o_hi.view(B, 32, 128)
    if wv_lo is not None and wv_hi is not None:
        return torch.einsum("bhd,hdo->bho", o_lo_v, wv_lo) + torch.einsum("bhd,hdo->bho", o_hi_v, wv_hi)
    return o_lo_v, o_hi_v
