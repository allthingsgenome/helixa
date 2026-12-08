"""Tests for HelixaNet architecture, calibration, safetensors export, and .pt parity."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
from helixa.encoding import ONEHOT_TABLE_CPU, SEQ_LEN, codes_to_onehot, pad_codes_centered
from helixa.export import export_checkpoints_to_hf_bundle
from helixa.hub import MODEL_REGISTRY, resolve_model_source
from helixa.model import (
    HelixaEnsemble,
    HelixaModel,
    HelixaNet,
    _project_dinuc_weights,
    count_parameters,
    resolve_device_and_amp,
)

REAL_CKPT_DIR = Path("/home/carlos/dev/genlab-runs/parm-k562/full_comparison/checkpoints")
REAL_CKPTS = [REAL_CKPT_DIR / f"run0034_frag_fold{k}.pt" for k in range(5)]
HAS_REAL_CKPTS = all(p.exists() for p in REAL_CKPTS)


def test_helixa_net_param_count_and_dinuc_orthogonality() -> None:
    cfg = HelixaArchConfig()
    net = HelixaNet(cfg)
    assert count_parameters(net) == 517_143
    assert len(net.state_dict()) == 266

    # Triple-centered ANOVA dinucleotide weight projection must have zero means on dims 1, 2, 3
    rng = torch.Generator().manual_seed(0)
    raw_w = torch.randn((8, 4, 4, 6), generator=rng)
    proj = _project_dinuc_weights(raw_w)
    assert torch.allclose(proj.mean(dim=1), torch.zeros((8, 4, 6)), atol=1e-6)
    assert torch.allclose(proj.mean(dim=2), torch.zeros((8, 4, 6)), atol=1e-6)
    assert torch.allclose(proj.mean(dim=3), torch.zeros((8, 4, 4)), atol=1e-6)


def test_helixa_net_forward_variable_lengths_and_zero_mask() -> None:
    net = HelixaNet(HelixaArchConfig()).eval()
    seqs = ["ACGT" * 5, "TATA" * 20, "CGCG" * 150]
    codes = pad_codes_centered(seqs, seq_len=SEQ_LEN)
    x = codes_to_onehot(torch.from_numpy(codes), ONEHOT_TABLE_CPU)
    with torch.no_grad():
        out = net(x)
        # All-zero padding edge case must not yield NaN
        out_zero = net(torch.zeros((1, 4, SEQ_LEN), dtype=torch.float32))
    assert out.shape == (3,)
    assert torch.isfinite(out).all()
    assert torch.isfinite(out_zero).all()


def test_resolve_device_and_amp_portability() -> None:
    dev, use_amp, dtype = resolve_device_and_amp("cpu")
    assert dev.type == "cpu"
    assert use_amp is False
    assert dtype == torch.float32

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.is_bf16_supported", return_value=True),
    ):
        dev_bf, amp_bf, dt_bf = resolve_device_and_amp("auto")
        assert dev_bf.type == "cuda"
        assert amp_bf is True
        assert dt_bf == torch.bfloat16

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.is_bf16_supported", return_value=False),
    ):
        dev_fp, amp_fp, dt_fp = resolve_device_and_amp("auto")
        assert dev_fp.type == "cuda"
        assert amp_fp is True
        assert dt_fp == torch.float16


def test_save_and_load_pretrained_roundtrip_and_registry(tmp_path: Path) -> None:
    assert "k562" in MODEL_REGISTRY
    assert MODEL_REGISTRY["k562"]["repo_id"] == "allthingsgenome/helixa-k562"

    arch = HelixaArchConfig(
        stem_branch_channels=8,
        stage1_channels=16,
        stage2_channels=16,
        stage3_channels=16,
        stage1_blocks=1,
        stage2_blocks=1,
        stage3_blocks=1,
        readout_queries=2,
        readout_cross_dim=16,
        readout_out_per_query=8,
        head_hidden=16,
        ffn_hidden=32,
    )
    torch.manual_seed(7)
    models = []
    for k in range(2):
        net = HelixaNet(arch).eval()
        meta = FoldMetadata(
            fold=k,
            filename=f"fold{k}.safetensors",
            sha256="",
            y_mean=2.5 + 0.1 * k,
            y_std=1.8,
            cal_a=0.97,
            cal_b=0.15,
            best_epoch=10,
            val_metrics={"pearson_r": 0.85},
        )
        models.append(HelixaModel(net=net, metadata=meta, device=torch.device("cpu")))

    ens = HelixaEnsemble(
        models=models,
        config=HelixaEnsembleConfig(
            cell_type="K562",
            n_params=count_parameters(models[0].net),
            arch=arch,
            folds=[m.metadata for m in models],
        ),
    )
    save_dir = tmp_path / "mini_bundle"
    ens.save_pretrained(save_dir)

    assert (save_dir / "config.json").exists()
    assert (save_dir / "fold0.safetensors").exists()
    assert (save_dir / "fold1.safetensors").exists()
    assert (save_dir / "checksums.sha256").exists()
    assert resolve_model_source(save_dir) == save_dir

    reloaded = HelixaEnsemble.from_pretrained(save_dir, device="cpu")
    seqs = ["ACGTACGT" * 9, "GGGGCCCCAAAATTTT" * 15]
    p1 = ens.predict(seqs, batch_size=2)
    p2, fold_preds = reloaded.predict(seqs, batch_size=2, return_fold_preds=True)
    assert isinstance(p1, np.ndarray)
    assert fold_preds.shape == (2, 2)
    assert np.allclose(p1, p2, atol=1e-6)
    assert np.allclose(p2, fold_preds.mean(axis=0), atol=1e-6)

    single = HelixaModel.from_pretrained(save_dir, fold=1, device="cpu")
    p_single = single.predict(seqs, batch_size=2)
    assert np.allclose(p_single, fold_preds[1], atol=1e-6)


@pytest.mark.skipif(not HAS_REAL_CKPTS, reason="Local run0034_frag_fold0..4.pt not available")
def test_export_real_checkpoints_bit_for_bit_parity(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "helixa-k562"
    export_checkpoints_to_hf_bundle(REAL_CKPTS, bundle_dir, cell_type="K562")

    assert (bundle_dir / "config.json").exists()
    assert (bundle_dir / "checksums.sha256").exists()
    assert (bundle_dir / "README.md").exists()

    # Verify SHA-256 checksums for every exported fold
    ens_cfg = HelixaEnsembleConfig.model_validate_json(
        (bundle_dir / "config.json").read_text(encoding="utf-8")
    )
    assert ens_cfg.n_params == 517_143
    assert len(ens_cfg.folds) == 5
    for fm in ens_cfg.folds:
        fpath = bundle_dir / fm.filename
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert digest == fm.sha256

    # Short (70bp), median (232bp), and full-length (600bp) test sequences
    rng = np.random.default_rng(1234)
    alphabet = np.array(list("ACGT"))
    test_seqs = [
        "".join(rng.choice(alphabet, size=70)),
        "".join(rng.choice(alphabet, size=232)),
        "".join(rng.choice(alphabet, size=600)),
        "TATAAA" + "".join(rng.choice(alphabet, size=220)) + "GGGCGG",
    ]
    codes = pad_codes_centered(test_seqs, seq_len=SEQ_LEN)
    x = codes_to_onehot(torch.from_numpy(codes), ONEHOT_TABLE_CPU)

    # Reference predictions directly from original .pt checkpoints
    ref_fold_preds = []
    for ckpt_path in REAL_CKPTS:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net = HelixaNet(HelixaArchConfig(**ckpt["arch_cfg"])).eval()
        net.load_state_dict(ckpt["state_dict"], strict=True)
        with torch.no_grad():
            raw = net(x).numpy().astype(np.float64)
        cal = ckpt["cal_a"] * (raw * ckpt["y_std"] + ckpt["y_mean"]) + ckpt["cal_b"]
        ref_fold_preds.append(cal)
    ref_fold_arr = np.stack(ref_fold_preds, axis=0)
    ref_ens = ref_fold_arr.mean(axis=0)

    # Exported safetensors predictions via HelixaEnsemble.from_pretrained
    loaded_ens = HelixaEnsemble.from_pretrained(bundle_dir, device="cpu")
    got_ens, got_folds = loaded_ens.predict(test_seqs, batch_size=4, return_fold_preds=True)

    for k in range(5):
        assert np.allclose(got_folds[k], ref_fold_arr[k], atol=1e-5), (
            f"Fold {k} max diff={np.max(np.abs(got_folds[k] - ref_fold_arr[k]))}"
        )
    assert np.allclose(got_ens, ref_ens, atol=1e-5), (
        f"Ensemble max diff={np.max(np.abs(got_ens - ref_ens))}"
    )


def test_hub_lazy_import_and_export_single_pass_sha256(tmp_path: Path) -> None:
    import subprocess
    import sys

    # helixa.hub must not eagerly import huggingface_hub when resolving local paths
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys; from pathlib import Path; "
        "from helixa.hub import list_registered_models, resolve_model_source; "
        "assert len(list_registered_models()) >= 1; "
        f"assert resolve_model_source(Path({str(tmp_path)!r})) == Path({str(tmp_path)!r}); "
        "assert 'huggingface_hub' not in sys.modules"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": src_dir, "PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    # Multi-fold export_checkpoints_to_hf_bundle produces exact SHA-256 digests and parity
    arch = HelixaArchConfig(
        seq_len=128,
        stem_branch_channels=8,
        stage1_channels=16,
        stage2_channels=16,
        stage3_channels=16,
        stage1_blocks=1,
        stage2_blocks=1,
        stage3_blocks=1,
        readout_queries=2,
        readout_cross_dim=16,
        readout_out_per_query=8,
        head_hidden=16,
        ffn_hidden=32,
    )
    ckpts: list[Path] = []
    for fold in range(2):
        torch.manual_seed(50 + fold)
        net = HelixaNet(arch).eval()
        p = tmp_path / f"fold{fold}.pt"
        torch.save(
            {
                "fold": fold,
                "arch_cfg": arch.model_dump(),
                "state_dict": net.state_dict(),
                "y_mean": 1.0 + fold,
                "y_std": 0.5,
                "cal_a": 1.0,
                "cal_b": 0.0,
                "best_epoch": 3,
                "val_metrics": {"pearson_r": 0.8},
            },
            p,
        )
        ckpts.append(p)

    out_dir = tmp_path / "exported"
    export_checkpoints_to_hf_bundle(ckpts, out_dir, cell_type="K562")
    cfg = HelixaEnsembleConfig.model_validate_json(
        (out_dir / "config.json").read_text(encoding="utf-8")
    )
    assert len(cfg.folds) == 2
    for fm in cfg.folds:
        fpath = out_dir / fm.filename
        assert fm.sha256 == hashlib.sha256(fpath.read_bytes()).hexdigest()


def test_eval_cache_invalidation_on_train_load_inplace_and_autocast() -> None:
    torch.manual_seed(101)
    net = HelixaNet(HelixaArchConfig()).eval()
    assert count_parameters(net) == 517_143
    assert len(net.state_dict()) == 266

    seqs = ["ACGT" * 18, "TATAAAGGGGCGGGGC" * 15, "CGCG" * 150]
    codes = pad_codes_centered(seqs, seq_len=SEQ_LEN)
    x = codes_to_onehot(torch.from_numpy(codes), ONEHOT_TABLE_CPU)
    x_zero = torch.zeros((1, 4, SEQ_LEN), dtype=torch.float32)

    # Unfused autograd-enabled eval pass vs folded inference_mode pass
    with torch.enable_grad():
        ref_y = net(x).detach()
        ref_zero = net(x_zero).detach()

    # Precomputed input helper must exist and match net(x)
    with torch.inference_mode():
        pre = HelixaNet._precompute_inputs(x, use_dinuc=net.use_dinuc_epistasis)
        got_y = net(x)
        got_pre = net._forward_precomputed(x, pre)
        got_zero = net(x_zero)

    assert torch.equal(got_y, got_pre)
    assert net._eval_cache is not None
    assert net.stem_k7._eval_cache is not None
    assert torch.allclose(got_y, ref_y, atol=1e-5), f"max diff={(got_y - ref_y).abs().max()}"
    assert torch.allclose(got_zero, ref_zero, atol=1e-5)
    assert torch.isfinite(got_zero).all()
    assert count_parameters(net) == 517_143
    assert len(net.state_dict()) == 266

    # 1) In-place weight mutation while staying in eval() (e.g. EMA with bn_resync_batches=0)
    with torch.no_grad():
        net.stem_k7.rc_conv.weight.mul_(0.5)
        net.stage1[0].g_conv.weight.mul_(0.7)
        net.rel_transformer.ls1.mul_(1.5)
        net.readout.queries.mul_(0.8)
    with torch.enable_grad():
        ref_mut = net(x).detach()
    with torch.inference_mode():
        got_mut = net(x)
    assert not torch.allclose(got_mut, got_y, atol=1e-4)
    assert torch.allclose(got_mut, ref_mut, atol=1e-5)

    # 2) Parent load_state_dict dispatches _load_from_state_dict to submodules
    torch.manual_seed(202)
    other = HelixaNet(HelixaArchConfig()).eval()
    net.load_state_dict(other.state_dict(), strict=True)
    assert net._eval_cache is None and net.stem_k7._eval_cache is None
    with torch.inference_mode():
        got_loaded = net(x)
        ref_loaded = other(x)
    assert torch.allclose(got_loaded, ref_loaded, atol=1e-6)

    # 3) Switching to train() clears caches and preserves full autograd gradients
    net.train()
    assert net._eval_cache is None and net.stem_k7._eval_cache is None
    out_tr = net(x)
    out_tr.sum().backward()
    grads_present = sum(
        1 for p in net.parameters() if p.grad is not None and torch.isfinite(p.grad).all()
    )
    assert grads_present == len(list(net.parameters()))
    net.eval()
    with torch.enable_grad():
        ref_after_tr = net(x).detach()
    with torch.inference_mode():
        got_after_tr = net(x)
    assert torch.allclose(got_after_tr, ref_after_tr, atol=1e-5)


def test_standalone_submodule_calls_backwards_compatible() -> None:
    from helixa.model import (
        AsymmetricRelPosTransformerBlock,
        HybridStemBranch,
        MaskAwareMultiQueryReadout,
        PreActGroupedResNeXtSEBlock,
    )

    torch.manual_seed(7)
    # HybridStemBranch with n_rc=0 and with use_dinuc=False
    x_dna = torch.zeros((2, 4, 32))
    x_dna[:, 0, 4:28] = 1.0
    stem_dir_only = HybridStemBranch(
        out_channels=1, kernel_size=7, use_dinuc_epistasis=True
    ).eval()
    stem_no_dinuc = HybridStemBranch(
        out_channels=8, kernel_size=7, use_dinuc_epistasis=False
    ).eval()
    for mod in (stem_dir_only, stem_no_dinuc):
        with torch.enable_grad():
            ref = mod(x_dna).detach()
        with torch.inference_mode():
            got = mod(x_dna)
        assert torch.allclose(got, ref, atol=1e-5)

    # Standalone PreActGroupedResNeXtSEBlock (without precomputed stats)
    blk = PreActGroupedResNeXtSEBlock(16, dilation=2, dropout=0.0, groups=4).eval()
    h = torch.randn(2, 16, 20)
    mask = torch.ones(2, 1, 20)
    mask[0, :, :4] = 0.0
    with torch.enable_grad():
        ref_b = blk(h, mask).detach()
    with torch.inference_mode():
        got_b = blk(h, mask)
    assert torch.allclose(got_b, ref_b, atol=1e-5)

    # Standalone Transformer + Readout with return_attn=True
    tr = AsymmetricRelPosTransformerBlock(16, 4, seq_tokens=10, ffn_hidden=32, dropout=0.0).eval()
    ro = MaskAwareMultiQueryReadout(
        16, n_queries=2, d_cross=16, n_heads=4, out_per_query=8, head_hidden=16, dropout=0.0
    ).eval()
    ht = torch.randn(2, 10, 16)
    vm = torch.tensor([[True] * 8 + [False, False], [False] * 10])
    ll = torch.zeros(2, 1)
    with torch.enable_grad():
        ref_t = tr(ht, vm).detach()
        ref_r = ro(ref_t, vm, ll, return_attn=True).detach()
    with torch.inference_mode():
        got_t = tr(ht, vm)
        got_r = ro(got_t, vm, ll, return_attn=True)
    assert ro.last_attn_weights is not None and ro.last_attn_weights.shape == (2, 4, 2, 10)
    assert torch.allclose(got_t, ref_t, atol=1e-5)
    assert torch.allclose(got_r, ref_r, atol=1e-5)


def test_helixa_k562_real_weights_eval_parity() -> None:
    bundle_dir = Path(__file__).resolve().parents[1] / "hf_release" / "helixa-k562"
    if not (bundle_dir / "config.json").exists():
        pytest.skip("Local hf_release/helixa-k562 bundle not present")

    ens = HelixaEnsemble.from_pretrained(bundle_dir, device="cpu")
    rng = np.random.default_rng(2026)
    alpha = np.array(list("ACGT"))
    seqs = [
        "".join(rng.choice(alpha, size=70)),
        "".join(rng.choice(alpha, size=232)),
        "".join(rng.choice(alpha, size=600)),
        "TATAAA" + "".join(rng.choice(alpha, size=180)) + "GGGCGG",
    ]
    ens_mean, ens_folds = ens.predict(seqs, batch_size=2, return_fold_preds=True)
    assert ens_folds.shape == (5, 4)
    assert np.allclose(ens_mean, ens_folds.mean(axis=0), atol=1e-12)

    # Compare against unfused autograd-enabled eval pass per fold
    codes = pad_codes_centered(seqs, seq_len=ens.seq_len)
    x = codes_to_onehot(torch.from_numpy(codes), ONEHOT_TABLE_CPU)
    for k, m in enumerate(ens.models):
        p_single = m.predict(seqs, batch_size=2)
        assert np.allclose(p_single, ens_folds[k], atol=1e-6)
        with torch.enable_grad():
            raw_unfused = m.net(x).detach().numpy().astype(np.float64)
        cal_unfused = m.calibrate(raw_unfused)
        assert np.allclose(ens_folds[k], cal_unfused, atol=1e-5), (
            f"Fold {k} max diff={np.max(np.abs(ens_folds[k] - cal_unfused))}"
        )
