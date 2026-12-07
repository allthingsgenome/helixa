"""Core HelixaNet PyTorch architecture, calibrated HelixaModel, and HelixaEnsemble."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
from helixa.encoding import (
    ADAPTOR_3P,
    ADAPTOR_5P,
    ONEHOT_TABLE_CPU,
    codes_to_onehot,
    pad_codes_centered,
)
from helixa.hub import resolve_model_source

_EXP_CAP = 3.5
_EXP_CAP_VAL = math.exp(_EXP_CAP)


def resolve_device_and_amp(device: str = "auto") -> tuple[torch.device, bool, torch.dtype]:
    """Resolve execution device and safe AMP precision across CUDA, MPS, and CPU.

    - CUDA with bf16 support (Ampere/Ada/Hopper: A100, L4, H100, G4): ``bfloat16``
    - Older CUDA GPUs (e.g. T4 sm_75): ``float16``
    - CPU / MPS: AMP disabled (``float32``)
    """
    req = device.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return dev, True, amp_dtype
    return dev, False, torch.float32


def count_parameters(model: nn.Module) -> int:
    """Return total number of scalar parameters in a PyTorch module."""
    return sum(int(p.numel()) for p in model.parameters())


def _stem_activation(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[1] // 2
    if half <= 0:
        return F.silu(x)
    x_exp = x[:, :half]
    clamped = torch.clamp(x_exp, min=-8.0, max=_EXP_CAP)
    act_exp = 0.5 * (torch.exp(clamped) + F.relu(x_exp - _EXP_CAP) * _EXP_CAP_VAL - 1.0)
    return torch.cat([act_exp, F.silu(x[:, half:])], dim=1)


def _compute_dinuc_onehot(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :, :-1].unsqueeze(2) * x[:, :, 1:].unsqueeze(1)).reshape(
        x.size(0), 16, x.size(2) - 1
    )


def _project_dinuc_weights(w: torch.Tensor) -> torch.Tensor:
    """Triple-centered ANOVA + zero-spatial-mean dinucleotide epistasis projection."""
    w = w - w.mean(dim=1, keepdim=True)
    w = w - w.mean(dim=2, keepdim=True)
    w = w - w.mean(dim=3, keepdim=True)
    return w


def _masked_max_pool1d(
    x: torch.Tensor, mask: torch.Tensor, kernel_size: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stride-k max-pool ensuring padded tokens never override valid negative activations."""
    x_fill = x.masked_fill(mask == 0, -1e4)
    pooled = F.max_pool1d(x_fill, kernel_size=kernel_size, stride=kernel_size)
    mask_down = F.max_pool1d(mask, kernel_size=kernel_size, stride=kernel_size)
    return pooled * mask_down, mask_down


class HybridStemBranch(nn.Module):
    """50/50 bidirectional RC-shared and strand-directional motif bank with dinuc epistasis."""

    def __init__(
        self, out_channels: int, kernel_size: int, use_dinuc_epistasis: bool = True
    ) -> None:
        super().__init__()
        self.pad = kernel_size // 2
        self.n_rc = out_channels // 2
        self.n_dir = out_channels - self.n_rc
        self.use_dinuc = bool(use_dinuc_epistasis) and kernel_size >= 3
        self.di_kernel_size = kernel_size - 1
        if self.n_rc > 0:
            self.rc_conv = nn.Conv1d(
                4, self.n_rc, kernel_size=kernel_size, padding=self.pad, bias=False
            )
            self.rc_bn = nn.BatchNorm1d(self.n_rc)
        self.dir_conv = nn.Conv1d(
            4, self.n_dir, kernel_size=kernel_size, padding=self.pad, bias=False
        )
        self.dir_bn = nn.BatchNorm1d(self.n_dir)
        if self.use_dinuc:
            self.di_weight = nn.Parameter(torch.zeros(out_channels, 4, 4, self.di_kernel_size))

    def forward(self, x: torch.Tensor, x_dinuc: torch.Tensor | None = None) -> torch.Tensor:
        if self.n_rc <= 0:
            raw_dir = self.dir_conv(x)
            if self.use_dinuc and x.size(2) >= 2:
                di_in = _compute_dinuc_onehot(x) if x_dinuc is None else x_dinuc
                w_dir_di = _project_dinuc_weights(self.di_weight).reshape(
                    self.n_dir, 16, self.di_kernel_size
                )
                raw_dir = raw_dir + F.conv1d(di_in, w_dir_di, padding=self.pad)
            return _stem_activation(self.dir_bn(raw_dir))

        w_rc = self.rc_conv.weight
        w_all = torch.cat([w_rc, torch.flip(w_rc, dims=(1, 2)), self.dir_conv.weight], dim=0)
        raw = F.conv1d(x, w_all, padding=self.pad)
        n_rc, bsz = self.n_rc, x.size(0)
        if self.use_dinuc and x.size(2) >= 2:
            di_in = _compute_dinuc_onehot(x) if x_dinuc is None else x_dinuc
            w_di = _project_dinuc_weights(self.di_weight)
            w_rc_di = w_di[:n_rc]
            w_rc_di_rev = w_rc_di.transpose(1, 2).flip(dims=(1, 2, 3))
            w_di_all = torch.cat([w_rc_di, w_rc_di_rev, w_di[n_rc:]], dim=0).reshape(
                2 * n_rc + self.n_dir, 16, self.di_kernel_size
            )
            raw = raw + F.conv1d(di_in, w_di_all, padding=self.pad)
        rc_act = _stem_activation(
            self.rc_bn(torch.cat([raw[:, :n_rc], raw[:, n_rc : 2 * n_rc]], dim=0))
        )
        rc_out = torch.maximum(rc_act[:bsz], rc_act[bsz:])
        dir_out = _stem_activation(self.dir_bn(raw[:, 2 * n_rc :]))
        return torch.cat([rc_out, dir_out], dim=1)


class PreActGroupedResNeXtSEBlock(nn.Module):
    """Pre-activation grouped-spatial dilated ResNeXt-SE block with mask-aware SE pooling."""

    def __init__(
        self, channels: int, dilation: int = 1, dropout: float = 0.10, groups: int = 4
    ) -> None:
        super().__init__()
        eff_groups = math.gcd(channels, max(1, groups))
        self.bn1 = nn.BatchNorm1d(channels)
        self.g_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=eff_groups,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout1d(dropout)
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(channels)
        se_hidden = max(16, channels // 4)
        self.se_fc1 = nn.Linear(channels * 2, se_hidden)
        self.se_fc2 = nn.Linear(se_hidden, channels)
        nn.init.constant_(self.bn3.weight, 0.2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.bn2(self.g_conv(F.silu(self.bn1(x))))))
        h = self.bn3(self.pw_conv(h)) * mask
        denom = mask.sum(dim=-1).clamp(min=1.0)
        mean_pool = h.sum(dim=-1) / denom
        max_pool = h.masked_fill(mask == 0, -1e4).amax(dim=-1)
        has_valid = (mask.sum(dim=-1) > 0).to(h.dtype)
        max_pool = max_pool * has_valid
        se_in = torch.cat([mean_pool, max_pool], dim=1)
        gate = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(se_in)))).unsqueeze(-1)
        out: torch.Tensor = (x + h * gate) * mask
        return out


class AsymmetricRelPosTransformerBlock(nn.Module):
    """Pre-LN asymmetric relative-position MHSA + SwiGLU block with strict key-padding mask."""

    rel_idx: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        seq_tokens: int,
        ffn_hidden: int,
        dropout: float = 0.10,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = math.gcd(d_model, max(1, int(n_heads)))
        self.head_dim = d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rel_bias = nn.Parameter(torch.zeros(self.n_heads, 2 * seq_tokens - 1))
        coords = torch.arange(seq_tokens, dtype=torch.long)
        self.register_buffer(
            "rel_idx", coords[:, None] - coords[None, :] + (seq_tokens - 1), persistent=False
        )
        self.ls1 = nn.Parameter(torch.full((d_model,), float(layer_scale_init)))

        ffn_hid = max(16, int(ffn_hidden))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_gate_up = nn.Linear(d_model, ffn_hid * 2, bias=False)
        self.ffn_drop = nn.Dropout(dropout)
        self.ffn_down = nn.Linear(ffn_hid, d_model, bias=False)
        self.ls2 = nn.Parameter(torch.full((d_model,), float(layer_scale_init)))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, T, D)``, ``valid_mask``: ``(B, T)`` bool (True = valid token)."""
        bsz, n_tok, _ = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(bsz, n_tok, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        logits = logits + self.rel_bias[:, self.rel_idx].float().unsqueeze(0)
        key_pad = ~valid_mask
        all_pad = key_pad.all(dim=-1, keepdim=True)
        safe_key_pad = key_pad & (~all_pad)
        logits = logits.masked_fill(safe_key_pad[:, None, None, :], -1e9)
        attn = F.softmax(logits, dim=-1).to(v.dtype)
        attn = attn * (~safe_key_pad)[:, None, None, :].to(v.dtype)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, n_tok, self.d_model)
        x = x + self.ls1 * self.resid_drop(self.out_proj(ctx))

        gate, up = self.ffn_gate_up(self.norm2(x)).chunk(2, dim=-1)
        ffn_out = self.ffn_down(self.ffn_drop(F.silu(gate) * up))
        x = x + self.ls2 * self.resid_drop(ffn_out)
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class MaskAwareMultiQueryReadout(nn.Module):
    """Learned multi-query cross-attention + masked max/mean pooling over variable fragments."""

    def __init__(
        self,
        d_model: int,
        n_queries: int = 8,
        d_cross: int = 64,
        n_heads: int = 4,
        out_per_query: int = 24,
        head_hidden: int = 96,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.n_queries = int(n_queries)
        self.d_cross = int(d_cross)
        self.n_heads = math.gcd(self.d_cross, max(1, int(n_heads)))
        self.head_dim = self.d_cross // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.queries = nn.Parameter(torch.empty(1, self.n_queries, self.d_cross))
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        self.k_norm = nn.LayerNorm(d_model)
        self.k_proj = nn.Linear(d_model, self.d_cross, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_cross, bias=False)
        self.attn_drop = nn.Dropout(dropout * 0.5)
        self.out_proj = nn.Linear(self.d_cross, int(out_per_query), bias=True)

        readout_dim = self.n_queries * int(out_per_query) + d_model * 2 + 1
        self.head_norm = nn.LayerNorm(readout_dim)
        self.head = nn.Sequential(
            nn.Linear(readout_dim, int(head_hidden)),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(int(head_hidden), 1),
        )
        self.last_attn_weights: torch.Tensor | None = None

    def forward(
        self,
        h_tok: torch.Tensor,
        valid_mask: torch.Tensor,
        log_len_feat: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor:
        """Forward pass: ``h_tok (B, T, D)``, ``valid_mask (B, T)``, ``log_len_feat (B, 1)``."""
        bsz, n_tok, _ = h_tok.shape
        h_norm = self.k_norm(h_tok)
        q = (
            self.queries.expand(bsz, -1, -1)
            .reshape(bsz, self.n_queries, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = self.k_proj(h_norm).reshape(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_tok).reshape(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        key_pad = ~valid_mask
        all_pad = key_pad.all(dim=-1, keepdim=True)
        safe_key_pad = key_pad & (~all_pad)
        logits = logits.masked_fill(safe_key_pad[:, None, None, :], -1e9)
        attn = F.softmax(logits, dim=-1).to(v.dtype)
        attn = attn * (~safe_key_pad)[:, None, None, :].to(v.dtype)
        if return_attn:
            self.last_attn_weights = attn.detach()
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, self.n_queries, self.d_cross)
        q_feats = self.out_proj(ctx).flatten(1)

        m_f = valid_mask.unsqueeze(-1).to(h_tok.dtype)
        denom = m_f.sum(dim=1).clamp(min=1.0)
        mean_feat = (h_tok * m_f).sum(dim=1) / denom
        max_feat = h_tok.masked_fill(~valid_mask.unsqueeze(-1), -1e4).amax(dim=1)
        has_valid = (valid_mask.any(dim=1, keepdim=True)).to(h_tok.dtype)
        max_feat = max_feat * has_valid

        fused = torch.cat([q_feats, max_feat, mean_feat, log_len_feat.to(h_tok.dtype)], dim=1)
        out: torch.Tensor = self.head(self.head_norm(fused)).squeeze(-1)
        return out


class HelixaNet(nn.Module):
    """Fragment-native multi-scale ResNeXt-SE + Asymmetric RelPos Transformer for promoter activity.

    Preserves exact 266-key ``state_dict`` compatibility with GenLab ``HybridParmResNeXtCNNFrag``.
    """

    def __init__(self, cfg: HelixaArchConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else HelixaArchConfig()
        seq_len = int(self.cfg.seq_len)
        if seq_len % 8 != 0:
            raise ValueError(f"seq_len must be divisible by 8, got {seq_len}")
        l3 = seq_len // 8

        stem_ch = int(self.cfg.stem_branch_channels)
        s1_ch = int(self.cfg.stage1_channels)
        s2_ch = int(self.cfg.stage2_channels)
        s3_ch = int(self.cfg.stage3_channels)
        n_s1 = int(self.cfg.stage1_blocks)
        n_s2 = int(self.cfg.stage2_blocks)
        n_s3 = int(self.cfg.stage3_blocks)
        groups = int(self.cfg.resnext_groups)
        block_drop = float(self.cfg.block_dropout)
        head_drop = float(self.cfg.head_dropout)
        use_dinuc = bool(self.cfg.use_dinuc_epistasis)

        self.use_dinuc_epistasis = use_dinuc
        self.stem_k7 = HybridStemBranch(stem_ch, 7, use_dinuc)
        self.stem_k11 = HybridStemBranch(stem_ch, 11, use_dinuc)
        self.stem_k15 = HybridStemBranch(stem_ch, 15, use_dinuc)

        self.proj_conv = nn.Conv1d(stem_ch * 3, s1_ch, kernel_size=1, bias=False)
        self.proj_bn = nn.BatchNorm1d(s1_ch)
        self.stage1 = nn.ModuleList(
            [
                PreActGroupedResNeXtSEBlock(s1_ch, (1, 2, 4)[min(i, 2)], block_drop, groups)
                for i in range(n_s1)
            ]
        )
        self.s1_post_bn = nn.BatchNorm1d(s1_ch)

        self.down1_conv = nn.Conv1d(s1_ch * 2, s2_ch, kernel_size=1, bias=False)
        self.down1_bn = nn.BatchNorm1d(s2_ch)
        self.stage2 = nn.ModuleList(
            [
                PreActGroupedResNeXtSEBlock(s2_ch, (1, 2, 4)[min(i, 2)], block_drop, groups)
                for i in range(n_s2)
            ]
        )
        self.s2_post_bn = nn.BatchNorm1d(s2_ch)

        self.down2_conv = nn.Conv1d(s2_ch * 2, s3_ch, kernel_size=1, bias=False)
        self.down2_bn = nn.BatchNorm1d(s3_ch)
        self.stage3 = nn.ModuleList(
            [
                PreActGroupedResNeXtSEBlock(s3_ch, (1, 2, 4)[min(i, 2)], block_drop, groups)
                for i in range(n_s3)
            ]
        )
        self.s3_post_bn = nn.BatchNorm1d(s3_ch)

        self.rel_transformer = AsymmetricRelPosTransformerBlock(
            d_model=s3_ch,
            n_heads=int(self.cfg.attn_heads),
            seq_tokens=l3,
            ffn_hidden=int(self.cfg.ffn_hidden),
            dropout=block_drop,
            layer_scale_init=float(self.cfg.layer_scale_init),
        )
        self.readout = MaskAwareMultiQueryReadout(
            d_model=s3_ch,
            n_queries=int(self.cfg.readout_queries),
            d_cross=int(self.cfg.readout_cross_dim),
            n_heads=int(self.cfg.readout_cross_heads),
            out_per_query=int(self.cfg.readout_out_per_query),
            head_hidden=int(self.cfg.head_hidden),
            dropout=head_drop,
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor:
        mask_bp = (x.abs().sum(dim=1, keepdim=True) > 0.0).to(x.dtype)
        valid_len = mask_bp.sum(dim=-1).clamp(min=1.0)
        log_len_feat = torch.log(valid_len / float(x.size(-1)))

        x_dinuc = _compute_dinuc_onehot(x) if self.use_dinuc_epistasis else None
        stem = torch.cat(
            [self.stem_k7(x, x_dinuc), self.stem_k11(x, x_dinuc), self.stem_k15(x, x_dinuc)],
            dim=1,
        )
        h1, m1 = _masked_max_pool1d(stem * mask_bp, mask_bp, kernel_size=2)

        h1 = F.silu(self.proj_bn(self.proj_conv(h1))) * m1
        for blk in self.stage1:
            h1 = blk(h1, m1)
        h1 = F.silu(self.s1_post_bn(h1)) * m1

        h1_max, m2 = _masked_max_pool1d(h1, m1, kernel_size=2)
        m1_cnt = F.avg_pool1d(m1, kernel_size=2, stride=2).clamp(min=1e-4)
        h1_avg = (F.avg_pool1d(h1, kernel_size=2, stride=2) / m1_cnt) * m2
        h2 = F.silu(self.down1_bn(self.down1_conv(torch.cat([h1_max, h1_avg], dim=1)))) * m2
        for blk in self.stage2:
            h2 = blk(h2, m2)
        h2 = F.silu(self.s2_post_bn(h2)) * m2

        h2_max, m3 = _masked_max_pool1d(h2, m2, kernel_size=2)
        m2_cnt = F.avg_pool1d(m2, kernel_size=2, stride=2).clamp(min=1e-4)
        h2_avg = (F.avg_pool1d(h2, kernel_size=2, stride=2) / m2_cnt) * m3
        h3 = F.silu(self.down2_bn(self.down2_conv(torch.cat([h2_max, h2_avg], dim=1)))) * m3
        for blk in self.stage3:
            h3 = blk(h3, m3)
        h3 = F.silu(self.s3_post_bn(h3)) * m3

        valid_s3 = m3.squeeze(1) > 0.5
        h_tok = self.rel_transformer(h3.transpose(1, 2), valid_s3)
        out: torch.Tensor = self.readout(h_tok, valid_s3, log_len_feat, return_attn=return_attn)
        return out


class HelixaModel:
    """Single calibrated ``HelixaNet`` fold ready for batched inference."""

    def __init__(
        self,
        net: HelixaNet,
        metadata: FoldMetadata,
        device: torch.device,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.float32,
        adaptor_5p: str = ADAPTOR_5P,
        adaptor_3p: str = ADAPTOR_3P,
    ) -> None:
        self.net = net.to(device).eval()
        self.metadata = metadata
        self.device = device
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.adaptor_5p = adaptor_5p
        self.adaptor_3p = adaptor_3p
        self._table = ONEHOT_TABLE_CPU.to(device)

    def calibrate(self, raw_preds: np.ndarray) -> np.ndarray:
        """Apply exact per-fold affine calibration: ``cal_a * (raw * y_std + y_mean) + cal_b``."""
        m = self.metadata
        return (m.cal_a * (raw_preds.astype(np.float64) * m.y_std + m.y_mean) + m.cal_b).astype(
            np.float64
        )

    @torch.no_grad()
    def predict_codes(
        self,
        codes: np.ndarray,
        batch_size: int = 512,
        return_raw: bool = False,
    ) -> np.ndarray:
        """Predict activity from pre-encoded ``(N, seq_len)`` uint8 code array."""
        if codes.ndim != 2 or codes.shape[1] != self.net.cfg.seq_len:
            raise ValueError(
                f"Expected codes shape (N, {self.net.cfg.seq_len}), got {tuple(codes.shape)}"
            )
        n = int(codes.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.float64)
        self.net.eval()
        out_parts: list[np.ndarray] = []
        for st in range(0, n, batch_size):
            batch_np = codes[st : st + batch_size]
            batch_t = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
            x = codes_to_onehot(batch_t, self._table)
            if self.use_amp and self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=True):
                    raw = self.net(x)
            else:
                raw = self.net(x)
            out_parts.append(raw.float().cpu().numpy())
        raw_all = np.concatenate(out_parts, axis=0).astype(np.float64)
        return raw_all if return_raw else self.calibrate(raw_all)

    def predict(
        self,
        seqs: Sequence[str],
        batch_size: int = 512,
        return_raw: bool = False,
    ) -> np.ndarray:
        """Predict calibrated (or raw) promoter activity for DNA sequence strings."""
        codes = pad_codes_centered(
            seqs,
            seq_len=self.net.cfg.seq_len,
            adaptor_5p=self.adaptor_5p,
            adaptor_3p=self.adaptor_3p,
        )
        return self.predict_codes(codes, batch_size=batch_size, return_raw=return_raw)

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path = "k562",
        fold: int = 0,
        device: str = "auto",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> HelixaModel:
        """Load a single calibrated fold from a local bundle, alias, or Hugging Face Hub repo."""
        ens = HelixaEnsemble.from_pretrained(
            model_id_or_path=model_id_or_path,
            folds=[fold],
            device=device,
            revision=revision,
            cache_dir=cache_dir,
        )
        return ens.models[0]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HelixaEnsemble:
    """Multi-fold calibrated ``HelixaNet`` ensemble with Hugging Face Hub loading."""

    def __init__(self, models: Sequence[HelixaModel], config: HelixaEnsembleConfig) -> None:
        if not models:
            raise ValueError("HelixaEnsemble requires at least one HelixaModel fold.")
        self.models: list[HelixaModel] = list(models)
        self.config: HelixaEnsembleConfig = config
        self.device: torch.device = self.models[0].device

    @property
    def cell_type(self) -> str:
        return self.config.cell_type

    @property
    def seq_len(self) -> int:
        return int(self.config.arch.seq_len)

    @property
    def fold_ids(self) -> list[int]:
        return [m.metadata.fold for m in self.models]

    @overload
    def predict_codes(
        self,
        codes: np.ndarray,
        batch_size: int = 512,
        return_fold_preds: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def predict_codes(
        self,
        codes: np.ndarray,
        batch_size: int = 512,
        return_fold_preds: Literal[True] = True,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def predict_codes(
        self,
        codes: np.ndarray,
        batch_size: int = 512,
        return_fold_preds: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict ensemble mean activity from pre-encoded ``(N, seq_len)`` uint8 codes."""
        fold_preds = np.stack(
            [m.predict_codes(codes, batch_size=batch_size, return_raw=False) for m in self.models],
            axis=0,
        )
        mean_preds: np.ndarray = np.asarray(fold_preds.mean(axis=0), dtype=np.float64)
        if return_fold_preds:
            return mean_preds, fold_preds
        return mean_preds

    @overload
    def predict(
        self,
        seqs: Sequence[str],
        batch_size: int = 512,
        return_fold_preds: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def predict(
        self,
        seqs: Sequence[str],
        batch_size: int = 512,
        return_fold_preds: Literal[True] = True,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def predict(
        self,
        seqs: Sequence[str],
        batch_size: int = 512,
        return_fold_preds: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict promoter activity for DNA sequence strings."""
        codes = pad_codes_centered(
            seqs,
            seq_len=self.config.arch.seq_len,
            adaptor_5p=self.config.adaptor_5p,
            adaptor_3p=self.config.adaptor_3p,
        )
        if return_fold_preds:
            return self.predict_codes(codes, batch_size=batch_size, return_fold_preds=True)
        return self.predict_codes(codes, batch_size=batch_size, return_fold_preds=False)

    def save_pretrained(self, save_dir: Path | str) -> Path:
        """Save ensemble as safetensors fold weights, ``config.json``, and ``checksums.sha256``."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        updated_folds: list[FoldMetadata] = []
        checksum_lines: list[str] = []

        for model in self.models:
            fname = model.metadata.filename or f"fold{model.metadata.fold}.safetensors"
            fpath = out_dir / fname
            tensors = {k: v.detach().cpu().contiguous() for k, v in model.net.state_dict().items()}
            st_meta = {
                "model_type": self.config.model_type,
                "cell_type": self.config.cell_type,
                "fold": str(model.metadata.fold),
                "y_mean": repr(model.metadata.y_mean),
                "y_std": repr(model.metadata.y_std),
                "cal_a": repr(model.metadata.cal_a),
                "cal_b": repr(model.metadata.cal_b),
                "n_params": str(count_parameters(model.net)),
            }
            save_file(tensors, str(fpath), metadata=st_meta)
            digest = _sha256_file(fpath)
            checksum_lines.append(f"{digest}  {fname}")
            updated_folds.append(
                model.metadata.model_copy(update={"filename": fname, "sha256": digest})
            )

        new_cfg = self.config.model_copy(
            update={
                "n_params": count_parameters(self.models[0].net),
                "folds": updated_folds,
            }
        )
        (out_dir / "config.json").write_text(
            new_cfg.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "checksums.sha256").write_text(
            "\n".join(checksum_lines) + "\n", encoding="utf-8"
        )
        self.config = new_cfg
        return out_dir

    @classmethod
    def _from_single_pt(
        cls,
        pt_path: Path,
        dev: torch.device,
        use_amp: bool,
        amp_dtype: torch.dtype,
    ) -> HelixaEnsemble:
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        arch = HelixaArchConfig(**ckpt.get("arch_cfg", {}))
        net = HelixaNet(arch)
        net.load_state_dict(ckpt["state_dict"], strict=True)
        fold_id = int(ckpt.get("fold", 0))
        fm = FoldMetadata(
            fold=fold_id,
            filename=pt_path.name,
            sha256=_sha256_file(pt_path),
            y_mean=float(ckpt.get("y_mean", 0.0)),
            y_std=float(ckpt.get("y_std", 1.0)),
            cal_a=float(ckpt.get("cal_a", 1.0)),
            cal_b=float(ckpt.get("cal_b", 0.0)),
            best_epoch=ckpt.get("best_epoch"),
            val_metrics={k: float(v) for k, v in ckpt.get("val_metrics", {}).items()},
        )
        cfg = HelixaEnsembleConfig(
            cell_type=str(ckpt.get("cell_type", "K562")),
            n_params=count_parameters(net),
            arch=arch,
            folds=[fm],
        )
        model = HelixaModel(
            net=net,
            metadata=fm,
            device=dev,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            adaptor_5p=cfg.adaptor_5p,
            adaptor_3p=cfg.adaptor_3p,
        )
        return cls(models=[model], config=cfg)

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path = "k562",
        folds: Sequence[int] | None = None,
        device: str = "auto",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> HelixaEnsemble:
        """Load a Helixa ensemble from a local directory, ``.pt`` file, alias, or HF Hub repo."""
        dev, use_amp, amp_dtype = resolve_device_and_amp(device)
        source = resolve_model_source(
            model_id_or_path=model_id_or_path, revision=revision, cache_dir=cache_dir
        )

        if source.is_file():
            if source.suffix == ".pt":
                return cls._from_single_pt(source, dev, use_amp, amp_dtype)
            raise ValueError(
                f"Expected a bundle directory with config.json or a .pt file, got {source}"
            )

        cfg_path = source / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Model directory '{source}' is missing config.json")
        cfg = HelixaEnsembleConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))

        if folds is not None:
            wanted = list(folds)
            fold_map = {f.fold: f for f in cfg.folds}
            selected: list[FoldMetadata] = []
            for fid in wanted:
                if fid not in fold_map:
                    raise ValueError(
                        f"Requested fold {fid} not available in {source}. "
                        f"Available folds: {sorted(fold_map)}"
                    )
                selected.append(fold_map[fid])
        else:
            selected = list(cfg.folds)

        models: list[HelixaModel] = []
        for fm in selected:
            wpath = source / fm.filename
            if not wpath.exists():
                raise FileNotFoundError(f"Missing fold weight file: {wpath}")
            state_dict = load_file(str(wpath), device="cpu")
            net = HelixaNet(cfg.arch)
            net.load_state_dict(state_dict, strict=True)
            models.append(
                HelixaModel(
                    net=net,
                    metadata=fm,
                    device=dev,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    adaptor_5p=cfg.adaptor_5p,
                    adaptor_3p=cfg.adaptor_3p,
                )
            )

        loaded_cfg = cfg.model_copy(update={"folds": selected})
        return cls(models=models, config=loaded_cfg)
