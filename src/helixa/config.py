"""Pydantic configuration schemas for Helixa models and ensembles."""

from __future__ import annotations

from pydantic import BaseModel, Field

from helixa._constants import ADAPTOR_3P, ADAPTOR_5P, SEQ_LEN


class HelixaArchConfig(BaseModel):
    """Architecture hyperparameters for ``HelixaNet`` (default: 517,143 params/fold)."""

    seq_len: int = Field(default=SEQ_LEN, ge=64)
    stem_branch_channels: int = Field(default=48, ge=2)
    use_dinuc_epistasis: bool = Field(default=True)
    stage1_channels: int = Field(default=64, ge=8)
    stage2_channels: int = Field(default=96, ge=8)
    stage3_channels: int = Field(default=128, ge=8)
    stage1_blocks: int = Field(default=2, ge=1)
    stage2_blocks: int = Field(default=3, ge=1)
    stage3_blocks: int = Field(default=3, ge=1)
    resnext_groups: int = Field(default=4, ge=1)
    attn_heads: int = Field(default=4, ge=1)
    ffn_hidden: int = Field(default=128, ge=16)
    layer_scale_init: float = Field(default=0.1, gt=0.0)
    readout_queries: int = Field(default=8, ge=1)
    readout_cross_dim: int = Field(default=64, ge=8)
    readout_cross_heads: int = Field(default=4, ge=1)
    readout_out_per_query: int = Field(default=24, ge=4)
    head_hidden: int = Field(default=96, ge=8)
    block_dropout: float = Field(default=0.10, ge=0.0, lt=1.0)
    head_dropout: float = Field(default=0.20, ge=0.0, lt=1.0)


class FoldMetadata(BaseModel):
    """Per-fold weight file reference, integrity digest, and affine calibration parameters."""

    fold: int = Field(ge=0)
    filename: str
    sha256: str = ""
    y_mean: float = 0.0
    y_std: float = 1.0
    cal_a: float = 1.0
    cal_b: float = 0.0
    best_epoch: int | None = None
    val_metrics: dict[str, float] = Field(default_factory=dict)


class HelixaEnsembleConfig(BaseModel):
    """Top-level ``config.json`` schema for a Helixa model/ensemble release."""

    model_type: str = "helixa"
    format_version: str = "1.0"
    cell_type: str = "K562"
    adaptor_5p: str = ADAPTOR_5P
    adaptor_3p: str = ADAPTOR_3P
    n_params: int = 517_143
    arch: HelixaArchConfig = Field(default_factory=HelixaArchConfig)
    folds: list[FoldMetadata] = Field(default_factory=list)
