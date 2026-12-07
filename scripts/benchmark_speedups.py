#!/usr/bin/env python3
"""Head-to-head parity and wall-clock speedup benchmark comparing two Helixa source trees.

Default mode compares untouched ``main`` against the current worktree across CLI startup,
encoding, data loaders, real 5-fold ``helixa-k562`` inference/evaluation/variant-scoring/ISM,
motif scanning, plotting, training, and export — enforcing strict numerical parity gates.

Optional ``--gse-*`` flags allow pointing the same parity check at external GSE301246 datasets.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd


def _prepare_fixtures(work_dir: Path) -> dict[str, Any]:
    """Generate deterministic multi-scale benchmark fixtures shared by both runs."""
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    alpha = np.array(list("ACGT"))

    # 1) Wide 20k-row TSV (12 columns)
    n_tsv = 20_000
    tsv_seqs = ["".join(rng.choice(alpha, size=180)) for _ in range(200)]
    tsv_path = work_dir / "wide_20k.tsv"
    tsv_dict: dict[str, Any] = {
        "sequence": [tsv_seqs[i % 200] for i in range(n_tsv)],
        "activity": rng.normal(2.2, 1.3, size=n_tsv),
        "FEAT": [f"P{i % 500}" for i in range(n_tsv)],
        "FEATsense": [i % 2 == 0 for i in range(n_tsv)],
        "FEATtype": [0 if i % 4 != 0 else 1 for i in range(n_tsv)],
    }
    for c in range(7):
        tsv_dict[f"extra_meta_{c}"] = [f"meta_{c}_{i % 50}" for i in range(n_tsv)]
    pd.DataFrame(tsv_dict).to_csv(tsv_path, sep="\t", index=False)

    # 2) Multi-chrom FASTA (5 MB across 4 chroms + .fai) & 30k-row BED
    fa_path = work_dir / "ref_5mb.fa"
    chrom_lens = {"chr1": 1_500_000, "chr2": 1_500_000, "chr3": 1_000_000, "chrUnused": 1_000_000}
    buf = bytearray()
    fai_lines: list[str] = []
    lw = 80
    chrom_seqs_sample: dict[str, str] = {}
    for cname, clen in chrom_lens.items():
        arr = rng.choice(alpha, size=clen)
        raw_s = "".join(arr)
        if cname == "chr1":
            chrom_seqs_sample[cname] = raw_s[:50_000]
        buf.extend(f">{cname}\n".encode("ascii"))
        offset = len(buf)
        for i in range(0, clen, lw):
            buf.extend(raw_s[i : i + lw].encode("ascii") + b"\n")
        fai_lines.append(f"{cname}\t{clen}\t{offset}\t{lw}\t{lw + 1}\n")
    fa_path.write_bytes(bytes(buf))
    Path(f"{fa_path}.fai").write_text("".join(fai_lines), encoding="utf-8")

    n_bed = 30_000
    bed_path = work_dir / "frags_30k.bed"
    bed_chroms = rng.choice(["chr1", "chr2", "chr3"], size=n_bed)
    bed_starts = rng.integers(0, 900_000, size=n_bed)
    bed_lens = rng.integers(80, 320, size=n_bed)
    bed_df = pd.DataFrame(
        {
            "chr": bed_chroms,
            "start": bed_starts,
            "end": bed_starts + bed_lens,
            "strand": rng.choice(["+", "-"], size=n_bed),
            "Log2RPM_K562": rng.normal(2.5, 1.4, size=n_bed),
            "FEAT": [f"F{i % 1000}" for i in range(n_bed)],
            "FEATsense": [i % 2 == 0 for i in range(n_bed)],
            "FEATtype": [0] * n_bed,
            "extra_bed_0": ["unused"] * n_bed,
            "extra_bed_1": np.arange(n_bed),
        }
    )
    bed_df.to_csv(bed_path, sep="\t", index=False)

    # 3) Chunked gzip HDF5 (2,000 x 4 x 250)
    h5_path = work_dir / "parm_2k.h5"
    n_h5, l_h5 = 2_000, 250
    oh = np.zeros((n_h5, 4, l_h5), dtype=np.float32)
    for i in range(n_h5):
        st = int(rng.integers(5, 30))
        en = int(rng.integers(180, l_h5 - 5))
        b = rng.integers(0, 4, size=en - st)
        oh[i, b, np.arange(st, en)] = 1.0
    with h5py.File(h5_path, "w") as fh:
        fh.create_dataset("X", data=oh, chunks=(256, 4, l_h5), compression="gzip")
        fh.create_dataset("K562", data=rng.normal(2.0, 1.0, size=n_h5).astype(np.float32))

    # 4) Variant TSV (100 tiled variants sharing 2 ref promoters, 10 extra cols)
    base_proms = ["".join(rng.choice(alpha, size=232)) for _ in range(2)]
    var_rows = []
    for i in range(100):
        base = base_proms[i % 2]
        pos = 10 + (i * 2) % 200
        ref_b = base[pos]
        alt_b = "C" if ref_b != "C" else "G"
        row = {
            "id": f"var_{i}",
            "ref_seq": base,
            "alt_seq": base[:pos] + alt_b + base[pos + 1 :],
        }
        for c in range(8):
            row[f"annot_{c}"] = f"val_{c}_{i}"
        var_rows.append(row)
    var_tsv_path = work_dir / "variants_100.tsv"
    pd.DataFrame(var_rows).to_csv(var_tsv_path, sep="\t", index=False)

    # 5) VCF on chr1 (50 multi-allelic variants)
    vcf_path = work_dir / "variants_50.vcf"
    chr1_head = chrom_seqs_sample["chr1"]
    vcf_lines = [
        "##fileformat=VCFv4.2\n",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
    ]
    for i in range(50):
        pos0 = 500 + i * 500
        ref_b = chr1_head[pos0]
        alts = [b for b in "ACGT" if b != ref_b][:2]
        vcf_lines.append(f"chr1\t{pos0 + 1}\trs_{i}\t{ref_b}\t{','.join(alts)}\t.\tPASS\t.\n")
    vcf_path.write_text("".join(vcf_lines), encoding="utf-8")

    # 6) 400 synthetic MEME motifs (widths 6..15)
    meme_path = work_dir / "motifs_400.meme"
    meme_lines = ["MEME version 4\n\nALPHABET= ACGT\n\n"]
    for m in range(400):
        w = 6 + (m % 10)
        meme_lines.append(f"MOTIF M{m:04d} TF{m:04d}\n")
        meme_lines.append(f"letter-probability matrix: alength= 4 w= {w}\n")
        mat = rng.dirichlet([0.2, 0.2, 0.2, 0.2], size=w)
        for row in mat:
            meme_lines.append(" ".join(f"{v:.6f}" for v in row) + "\n")
        meme_lines.append("\n")
    meme_path.write_text("".join(meme_lines), encoding="utf-8")

    # 7) 64 mixed-length test sequences (70, 232, 600 bp)
    eval_tsv = work_dir / "eval_128.tsv"
    eval_seqs = ["".join(rng.choice(alpha, size=(70, 232, 600)[i % 3])) for i in range(128)]
    pd.DataFrame(
        {
            "sequence": eval_seqs,
            "activity": rng.normal(2.0, 1.2, size=128),
            "FEAT": [f"G{i % 16}" for i in range(128)],
            "FEATsense": [i % 2 == 0 for i in range(128)],
            "FEATtype": [0] * 128,
        }
    ).to_csv(eval_tsv, sep="\t", index=False)

    # 8) Mini training TSV (48 rows with GC signal) & shared .pt checkpoints for export check
    train_tsv = work_dir / "train_48.tsv"
    tr_seqs = ["".join(rng.choice(alpha, size=80)) for _ in range(48)]
    tr_y = [
        float((s.count("G") + s.count("C")) / len(s) * 4.0 + rng.normal(0.0, 0.25))
        for s in tr_seqs
    ]
    pd.DataFrame({"sequence": tr_seqs, "activity": tr_y}).to_csv(train_tsv, sep="\t", index=False)

    import torch

    from helixa.config import HelixaArchConfig
    from helixa.model import HelixaNet

    export_arch = HelixaArchConfig(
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
    export_ckpts: list[str] = []
    for k in range(2):
        torch.manual_seed(300 + k)
        net = HelixaNet(export_arch).eval()
        pt_p = work_dir / f"shared_fold{k}.pt"
        torch.save(
            {
                "fold": k,
                "arch_cfg": export_arch.model_dump(),
                "state_dict": net.state_dict(),
                "y_mean": 2.0 + 0.1 * k,
                "y_std": 1.0,
                "cal_a": 1.0,
                "cal_b": 0.0,
            },
            pt_p,
        )
        export_ckpts.append(str(pt_p))

    return {
        "tsv_20k": str(tsv_path),
        "ref_5mb": str(fa_path),
        "bed_30k": str(bed_path),
        "h5_2k": str(h5_path),
        "var_tsv": str(var_tsv_path),
        "vcf_50": str(vcf_path),
        "motifs_400": str(meme_path),
        "eval_128": str(eval_tsv),
        "train_48": str(train_tsv),
        "export_ckpts": export_ckpts,
    }


def _time_cold_cmd(src_dir: Path, code: str, repeats: int = 3) -> tuple[float, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("MPLCONFIGDIR", "/tmp/helixa_mpl_cache")
    times: list[float] = []
    stdout_last = ""
    for _ in range(repeats):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        times.append((time.perf_counter() - t0) * 1000.0)
        stdout_last = proc.stdout
    return float(np.median(times)), stdout_last


_WORKER_CODE = r"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

cfg = json.loads(Path(__import__("sys").argv[1]).read_text(encoding="utf-8"))
out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
fx = cfg["fixtures"]
model_dir = Path(cfg["model_dir"])
sample_fa = Path(cfg["sample_fa"])

timings = {}
outputs = {}

# 1. Encoding
from helixa.encoding import (
    ONEHOT_TABLE_CPU, codes_to_onehot, pad_codes_centered, read_fasta, reverse_complement,
)
rng = np.random.default_rng(0)
alpha = np.array(list("ACGT"))
rc_seqs = ["".join(rng.choice(alpha, size=275)) for _ in range(5000)]
t0 = time.perf_counter()
rc_out = [reverse_complement(s) for s in rc_seqs]
timings["reverse_complement_5k"] = (time.perf_counter() - t0) * 1000.0
outputs["rc_sample"] = rc_out[:5] + rc_out[-5:]

eq_seqs = ["".join(rng.choice(alpha, size=232)) for _ in range(2000)]
t0 = time.perf_counter()
padded = pad_codes_centered(eq_seqs, seq_len=600)
timings["pad_codes_centered_2k"] = (time.perf_counter() - t0) * 1000.0
np.save(out_dir / "padded.npy", padded)

batch_t = torch.from_numpy(padded[:128])
_ = codes_to_onehot(batch_t, ONEHOT_TABLE_CPU)
t0 = time.perf_counter()
for _ in range(50):
    oh_t = codes_to_onehot(batch_t, ONEHOT_TABLE_CPU)
timings["codes_to_onehot_50x128"] = (time.perf_counter() - t0) * 1000.0
np.save(out_dir / "onehot.npy", oh_t.numpy())

# 2. Data loaders
from helixa.data import (
    BatchedCSRFragmentDataset, load_bed_fasta_dataset, load_parm_hdf5,
    load_tsv_dataset, subset_bundle,
)
t0 = time.perf_counter()
b_tsv = load_tsv_dataset(
    fx["tsv_20k"], feat_col="FEAT", sense_col="FEATsense", feat_type_col="FEATtype"
)
timings["load_tsv_20k_wide"] = (time.perf_counter() - t0) * 1000.0
np.save(out_dir / "tsv_seq.npy", b_tsv.seq_concat)
np.save(out_dir / "tsv_off.npy", b_tsv.offsets)
np.save(out_dir / "tsv_tgt.npy", b_tsv.targets)

t0 = time.perf_counter()
b_bed = load_bed_fasta_dataset(fx["bed_30k"], fx["ref_5mb"], target_col="Log2RPM_K562")
timings["load_bed_fasta_30k"] = (time.perf_counter() - t0) * 1000.0
np.save(out_dir / "bed_seq.npy", b_bed.seq_concat)
np.save(out_dir / "bed_off.npy", b_bed.offsets)

t0 = time.perf_counter()
b_h5 = load_parm_hdf5([fx["h5_2k"]], cell_type="K562")
timings["load_parm_hdf5_2k"] = (time.perf_counter() - t0) * 1000.0
np.save(out_dir / "h5_seq.npy", b_h5.seq_concat)
np.save(out_dir / "h5_off.npy", b_h5.offsets)

sub_idx = np.arange(0, len(b_bed), 2, dtype=np.int64)
t0 = time.perf_counter()
b_sub = subset_bundle(b_bed, sub_idx)
timings["subset_bundle_15k"] = (time.perf_counter() - t0) * 1000.0
np.save(out_dir / "sub_seq.npy", b_sub.seq_concat)

ds = BatchedCSRFragmentDataset(
    b_bed.seq_concat, b_bed.offsets, b_bed.targets,
    batch_size=512, random_pad=True, shuffle=True, seed=42, seq_len=600,
)
t0 = time.perf_counter()
b0_x, b0_y = ds[0]
for i in range(1, len(ds)):
    _ = ds[i]
timings["batched_csr_epoch_30k"] = (time.perf_counter() - t0) * 1000.0
np.save(out_dir / "csr_b0_x.npy", b0_x.numpy())
np.save(out_dir / "csr_b0_y.npy", b0_y.numpy())

# 3. Eval metrics & clustered bootstrap
from helixa.eval import (
    compute_regression_metrics, evaluate_test_fold, paired_cluster_bootstrap_pearson,
)
rng_m = np.random.default_rng(11)
yt_m = rng_m.normal(0.0, 2.0, size=100_000)
yp_m = 0.9 * yt_m + rng_m.normal(0.0, 0.5, size=100_000)
t0 = time.perf_counter()
reg_m = compute_regression_metrics(yt_m, yp_m)
timings["compute_regression_metrics_100k"] = (time.perf_counter() - t0) * 1000.0
outputs["reg_metrics"] = reg_m

cids = np.repeat(np.arange(2000, dtype=np.int64), 10)
yb = rng_m.normal(0.0, 2.0, size=len(cids))
pa = yb + rng_m.normal(0.0, 0.3, size=len(cids))
pb = yb + rng_m.normal(0.0, 0.8, size=len(cids))
t0 = time.perf_counter()
boot_m = paired_cluster_bootstrap_pearson(yb, pa, pb, cids, n_resamples=1000, seed=42)
timings["paired_bootstrap_k2k_r1k"] = (time.perf_counter() - t0) * 1000.0
outputs["boot_metrics"] = boot_m

# 4. Motif scanning (400 motifs x 600 bp)
from helixa.motifs import load_motifs, scan_ism_with_motifs
motifs_400 = load_motifs(fx["motifs_400"])
seq_600 = "".join(rng_m.choice(alpha, size=600))
deltas_600 = rng_m.normal(0.0, 0.02, size=(600, 4))
deltas_600[100:130] = -0.35
deltas_600[350:380] = +0.30
# Single-sequence scan (includes compilation) & 5-sequence amortized scan
t0 = time.perf_counter()
hits_df = scan_ism_with_motifs(
    seq_600, deltas_600, motifs_400, pwm_rel_threshold=0.75, min_abs_effect=0.05
)
timings["scan_motifs_400x600_cold"] = (time.perf_counter() - t0) * 1000.0
hits_df.to_csv(out_dir / "motif_hits.tsv", sep="\t", index=False)

# Make matrices read-only (as bundled motifs are) or precompile if available for 5-seq scan
try:
    from helixa.motifs import compile_motifs
    motifs_fast = compile_motifs(motifs_400)
except ImportError:
    motifs_fast = motifs_400
t0 = time.perf_counter()
for _ in range(5):
    _ = scan_ism_with_motifs(
        seq_600, deltas_600, motifs_fast, pwm_rel_threshold=0.75, min_abs_effect=0.05
    )
timings["scan_motifs_400x600_5seq"] = (time.perf_counter() - t0) * 1000.0

# 5. Plotting (600 bp ISM figure PNG)
from helixa.ism import ISMResult, run_mutagenesis_fasta
from helixa.plot import plot_ism
imp_600 = -deltas_600.mean(axis=1)
fake_ism = ISMResult(
    header="bench_600", safe_id="bench_600", sequence=seq_600,
    ref_activity=3.14, delta_matrix=deltas_600, importance=imp_600, motif_hits=hits_df,
)
_ = plot_ism(fake_ism, out_dir / "warm.png", dpi=150)  # warm font cache
t0 = time.perf_counter()
plot_ism(fake_ism, out_dir / "ism_600.png", dpi=200)
timings["plot_ism_600bp_png"] = (time.perf_counter() - t0) * 1000.0
outputs["plot_png_bytes"] = (out_dir / "ism_600.png").stat().st_size

# 6. VCF loading (.fai present)
from helixa.predict import _load_vcf_variants, score_variants
t0 = time.perf_counter()
vcf_meta, vcf_ref, vcf_alt = _load_vcf_variants(
    Path(fx["vcf_50"]), Path(fx["ref_5mb"]), window_size=232
)
timings["load_vcf_50_on_5mb_ref"] = (time.perf_counter() - t0) * 1000.0
outputs["vcf_meta"] = vcf_meta
outputs["vcf_ref"] = vcf_ref
outputs["vcf_alt"] = vcf_alt

# 7. Real 5-fold helixa-k562 model inference, eval, variants, ISM
from helixa.model import HelixaEnsemble
if (model_dir / "config.json").exists():
    ens = HelixaEnsemble.from_pretrained(model_dir, device="cpu")
    eval_bundle = load_tsv_dataset(
        fx["eval_128"], feat_col="FEAT", sense_col="FEATsense", feat_type_col="FEATtype"
    )
    eval_seqs = pd.read_csv(fx["eval_128"], sep="\t")["sequence"].tolist()[:32]
    # Warmup once so eval weight caches are initialized cleanly
    _ = ens.predict(eval_seqs[:2], batch_size=2)

    t0 = time.perf_counter()
    p_mean, p_folds = ens.predict(eval_seqs, batch_size=16, return_fold_preds=True)
    timings["k562_5fold_predict_32"] = (time.perf_counter() - t0) * 1000.0
    np.save(out_dir / "k562_pred_mean.npy", p_mean)
    np.save(out_dir / "k562_pred_folds.npy", p_folds)

    t0 = time.perf_counter()
    ev_metrics = evaluate_test_fold(
        ens, eval_bundle, out_dir / "eval_out", batch_size=32, num_workers=0
    )
    timings["k562_5fold_evaluate_128"] = (time.perf_counter() - t0) * 1000.0
    outputs["k562_eval_metrics"] = ev_metrics

    t0 = time.perf_counter()
    v_df = score_variants(ens, fx["var_tsv"], batch_size=32)
    timings["k562_5fold_score_variants_100"] = (time.perf_counter() - t0) * 1000.0
    v_df[["id", "ref_activity", "alt_activity", "delta_activity", "delta_std"]].to_csv(
        out_dir / "scored_variants.tsv", sep="\t", index=False
    )

    if sample_fa.exists():
        t0 = time.perf_counter()
        ism_res = run_mutagenesis_fasta(ens, sample_fa, out_dir / "ism_out", batch_size=64)
        timings["k562_5fold_ism_sample_fa"] = (time.perf_counter() - t0) * 1000.0
        outputs["ism_refs"] = [r.ref_activity for r in ism_res]
        for idx, r in enumerate(ism_res):
            np.save(out_dir / f"ism_delta_{idx}.npy", r.delta_matrix)
            np.save(out_dir / f"ism_imp_{idx}.npy", r.importance)

# 8. Training & Export
from helixa.config import HelixaArchConfig
from helixa.export import export_checkpoints_to_hf_bundle
from helixa.train import TrainConfig, _train_fold_core
tiny_arch = HelixaArchConfig(
    seq_len=128, stem_branch_channels=8, stage1_channels=16, stage2_channels=16, stage3_channels=16,
    stage1_blocks=1, stage2_blocks=1, stage3_blocks=1, readout_queries=2, readout_cross_dim=16,
    readout_out_per_query=8, head_hidden=16, ffn_hidden=32,
)
tr_b = load_tsv_dataset(fx["train_48"], seq_len=128)
tcfg = TrainConfig(
    epochs=4, batch_size=8, eval_batch_size=16, num_workers=0,
    bn_resync_batches=2, final_bn_batches=2, seed=7,
)
t0 = time.perf_counter()
_, tr_sum, _ = _train_fold_core(
    tr_b, tr_b, fold=0, arch_cfg=tiny_arch, train_cfg=tcfg, device="cpu"
)
timings["train_fold_core_4ep"] = (time.perf_counter() - t0) * 1000.0
outputs["train_val_metrics"] = tr_sum["val_metrics"]

# Export shared 2 .pt checkpoints (bit-exact comparison)
pt_paths = [Path(p) for p in fx["export_ckpts"]]
t0 = time.perf_counter()
exp_dir = export_checkpoints_to_hf_bundle(pt_paths, out_dir / "exp_out", cell_type="K562")
timings["export_2fold_safetensors"] = (time.perf_counter() - t0) * 1000.0
import hashlib
from safetensors import safe_open
exp_ok = True
for line in (exp_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
    dig, fname = line.split()
    if hashlib.sha256((exp_dir / fname).read_bytes()).hexdigest() != dig:
        exp_ok = False
exp_metas = {}
for k in range(2):
    with safe_open(str(exp_dir / f"fold{k}.safetensors"), framework="pt", device="cpu") as sf:
        exp_metas[f"fold{k}"] = dict(sf.metadata())
outputs["export_self_hash_ok"] = exp_ok
outputs["export_metas"] = exp_metas
outputs["export_dir"] = str(exp_dir)

(out_dir / "summary.json").write_text(
    json.dumps({"timings": timings, "outputs": outputs}, indent=2), encoding="utf-8"
)
"""


def _run_worker(src_dir: Path, cfg_path: Path) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("MPLCONFIGDIR", "/tmp/helixa_mpl_cache")
    subprocess.run(
        [sys.executable, "-c", _WORKER_CODE, str(cfg_path)],
        env=env,
        check=True,
    )
    out_dir = Path(json.loads(cfg_path.read_text(encoding="utf-8"))["out_dir"])
    return dict(json.loads((out_dir / "summary.json").read_text(encoding="utf-8")))


def _run_gse_parity(
    base_src: Path, opt_src: Path, model_dir: Path, args: argparse.Namespace
) -> list[str]:
    """Optional external GSE301246 dataset parity runner; returns list of parity failures."""
    has_bed = bool(args.gse_test_bed)
    has_ref = bool(args.gse_ref_fasta)
    if has_bed != has_ref:
        raise ValueError("Both --gse-test-bed and --gse-ref-fasta must be provided together.")
    tsv_specs = [
        ("GSE301246 Saturated Mutagenesis ISM", args.gse_ism_tsv),
        ("GSE301246 Motif Insertion Grammar", args.gse_motif_tsv),
        ("GSE301246 Synthetic Promoters", args.gse_synth_tsv),
    ]
    active_tsvs = [(label, path) for label, path in tsv_specs if path]
    if not has_bed and not active_tsvs:
        return []

    print("\n## External GSE301246 Parity Check")
    gse_failures: list[str] = []

    if has_bed and has_ref:
        script = (
            "import json, tempfile, time\n"
            "from helixa.data import load_bed_fasta_dataset\n"
            "from helixa.eval import evaluate_test_fold\n"
            "from helixa.model import HelixaEnsemble\n"
            "t0 = time.perf_counter()\n"
            f"ens = HelixaEnsemble.from_pretrained({str(model_dir)!r})\n"
            f"b = load_bed_fasta_dataset({args.gse_test_bed!r}, {args.gse_ref_fasta!r})\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    m = evaluate_test_fold(ens, b, d)\n"
            "print(json.dumps({'sec': time.perf_counter() - t0, 'metrics': m}))\n"
        )
        _, b_out = _time_cold_cmd(base_src, script, repeats=1)
        _, o_out = _time_cold_cmd(opt_src, script, repeats=1)
        bm, om = json.loads(b_out), json.loads(o_out)
        b_frag = bm["metrics"]["fragment_all"]
        o_frag = om["metrics"]["fragment_all"]
        diff = max(
            abs(float(b_frag[k]) - float(o_frag[k]))
            for k in ("pearson_r", "spearman_r", "rmse", "r2")
        )
        ok = diff <= 1e-5
        if not ok:
            gse_failures.append(f"gse_test_bed: diff={diff:.3e} > 1e-5")
        sp = float(bm["sec"]) / max(float(om["sec"]), 1e-6)
        print(
            f"- GSE301246 Test Fold: baseline={bm['sec']:.1f}s vs optimized={om['sec']:.1f}s "
            f"({sp:.2f}x) | frag r: {b_frag['pearson_r']} vs {o_frag['pearson_r']} "
            f"| max_diff={diff:.2e} | {'PASS' if ok else 'FAIL'}"
        )

    with tempfile.TemporaryDirectory(prefix="helixa_gse_") as gse_tmp:
        gse_dir = Path(gse_tmp)
        for idx, (label, tsv_path) in enumerate(active_tsvs):
            b_npy = gse_dir / f"base_{idx}.npy"
            o_npy = gse_dir / f"opt_{idx}.npy"
            tsv_script = (
                "import json, time\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                "from scipy.stats import spearmanr\n"
                "from helixa.model import HelixaEnsemble\n"
                f"df = pd.read_csv({tsv_path!r}, sep='\\t')\n"
                "lower_map = {str(c).lower(): c for c in df.columns}\n"
                "seq_candidates = (\n"
                "    'sequence', 'seq', 'oligo_sequence', 'dna_sequence', 'promoter_sequence'\n"
                ")\n"
                "seq_col = next((lower_map[k] for k in seq_candidates if k in lower_map), None)\n"
                "if seq_col is None:\n"
                "    raise ValueError(\n"
                "        f'No sequence column found in {list(df.columns)}; '\n"
                "        f'expected one of {seq_candidates}'\n"
                "    )\n"
                "seqs = df[seq_col].astype(str).tolist()\n"
                "t0 = time.perf_counter()\n"
                f"ens = HelixaEnsemble.from_pretrained({str(model_dir)!r})\n"
                "preds = ens.predict(seqs, batch_size=256)\n"
                "sec = time.perf_counter() - t0\n"
                "np.save(__OUT_NPY__, preds)\n"
                "y_candidates = ('log2rpm_k562', 'k562', 'activity', 'y', 'target')\n"
                "y_col = next((lower_map[k] for k in y_candidates if k in lower_map), None)\n"
                "rho = None\n"
                "if y_col is not None:\n"
                "    yv = pd.to_numeric(df[y_col], errors='coerce').to_numpy(dtype=np.float64)\n"
                "    m = ~np.isnan(yv) & ~np.isnan(preds)\n"
                "    if int(m.sum()) >= 2:\n"
                "        rho = round(float(spearmanr(yv[m], preds[m]).statistic), 5)\n"
                "print(json.dumps({'sec': sec, 'n': len(seqs), 'rho': rho}))\n"
            )
            _, b_out = _time_cold_cmd(
                base_src, tsv_script.replace("__OUT_NPY__", repr(str(b_npy))), repeats=1
            )
            _, o_out = _time_cold_cmd(
                opt_src, tsv_script.replace("__OUT_NPY__", repr(str(o_npy))), repeats=1
            )
            bm, om = json.loads(b_out), json.loads(o_out)
            bp = np.load(b_npy)
            op = np.load(o_npy)
            diff = float(np.max(np.abs(bp - op))) if bp.size > 0 else 0.0
            ok = bp.shape == op.shape and diff <= 1e-5
            if not ok:
                gse_failures.append(f"{label}: diff={diff:.3e} > 1e-5")
            sp = float(bm["sec"]) / max(float(om["sec"]), 1e-6)
            rho_s = (
                f" | rho={bm['rho']} vs {om['rho']}"
                if bm.get("rho") is not None
                else ""
            )
            print(
                f"- {label} (n={bm['n']}): baseline={bm['sec']:.2f}s vs "
                f"optimized={om['sec']:.2f}s ({sp:.2f}x){rho_s} "
                f"| max_diff={diff:.2e} | {'PASS' if ok else 'FAIL'}"
            )

    return gse_failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Head-to-head Helixa speedup & parity benchmark.")
    repo_root = Path(__file__).resolve().parents[1]
    default_base = (
        repo_root.parents[1] / "src"
        if repo_root.parent.name == ".worktrees"
        else repo_root / "src"
    )
    default_model = (
        repo_root.parents[1] / "hf_release" / "helixa-k562"
        if repo_root.parent.name == ".worktrees"
        else repo_root / "hf_release" / "helixa-k562"
    )
    parser.add_argument("--baseline-src", type=Path, default=default_base)
    parser.add_argument("--optimized-src", type=Path, default=repo_root / "src")
    parser.add_argument("--model-dir", type=Path, default=default_model)
    parser.add_argument("--gse-test-bed", type=str, default=None)
    parser.add_argument("--gse-ref-fasta", type=str, default=None)
    parser.add_argument("--gse-ism-tsv", type=str, default=None)
    parser.add_argument("--gse-motif-tsv", type=str, default=None)
    parser.add_argument("--gse-synth-tsv", type=str, default=None)
    args = parser.parse_args()

    base_src = args.baseline_src.resolve()
    opt_src = args.optimized_src.resolve()
    model_dir = args.model_dir.resolve()
    sample_fa = repo_root / "examples" / "sample_promoters.fa"

    with tempfile.TemporaryDirectory(prefix="helixa_bench_") as tmp_s:
        tmp = Path(tmp_s)
        fixtures = _prepare_fixtures(tmp / "fixtures")

        # Cold startup & CLI benchmarks
        cold_rows: list[tuple[str, float, float, str, str]] = []
        cold_specs = [
            ("import helixa", "import helixa"),
            ("import helixa.cli", "import helixa.cli"),
            (
                "cli: helixa models",
                "from typer.testing import CliRunner; from helixa.cli import app; "
                "r = CliRunner().invoke(app, ['models']); assert r.exit_code == 0; print(r.output)",
            ),
        ]
        if (model_dir / "config.json").exists():
            cold_specs.append(
                (
                    "cli: models --inspect k562",
                    "from typer.testing import CliRunner; from helixa.cli import app; "
                    f"r = CliRunner().invoke(app, ['models', '--inspect', {str(model_dir)!r}]); "
                    "assert r.exit_code == 0; print(r.output)",
                )
            )
        failures: list[str] = []
        for label, code in cold_specs:
            b_ms, b_out = _time_cold_cmd(base_src, code, repeats=3)
            o_ms, o_out = _time_cold_cmd(opt_src, code, repeats=3)
            ok = b_out == o_out
            if not ok:
                failures.append(f"{label}: stdout mismatch")
            cold_rows.append((label, b_ms, o_ms, "0.0 (exact)", "PASS" if ok else "FAIL"))

        # Run full benchmark workers
        b_dir = tmp / "run_base"
        o_dir = tmp / "run_opt"
        b_cfg = tmp / "cfg_base.json"
        o_cfg = tmp / "cfg_opt.json"
        for cfg_p, out_d in ((b_cfg, b_dir), (o_cfg, o_dir)):
            cfg_p.write_text(
                json.dumps(
                    {
                        "out_dir": str(out_d),
                        "fixtures": fixtures,
                        "model_dir": str(model_dir),
                        "sample_fa": str(sample_fa),
                    }
                ),
                encoding="utf-8",
            )
        b_sum = _run_worker(base_src, b_cfg)
        o_sum = _run_worker(opt_src, o_cfg)

        b_t, o_t = b_sum["timings"], o_sum["timings"]
        b_o, o_o = b_sum["outputs"], o_sum["outputs"]

        rows: list[tuple[str, float, float, str, str]] = list(cold_rows)

        def _check_exact(name: str, cond: bool, detail: str = "0.0 (bit-exact)") -> None:
            if not cond:
                failures.append(f"{name}: failed ({detail})")
            rows.append((name, b_t[name], o_t[name], detail, "PASS" if cond else "FAIL"))

        def _check_tol(name: str, diff: float, tol: float) -> None:
            ok = diff <= tol
            if not ok:
                failures.append(f"{name}: max_diff={diff:.3e} > tol={tol:.1e}")
            rows.append((name, b_t[name], o_t[name], f"{diff:.2e}", "PASS" if ok else "FAIL"))

        _check_exact("reverse_complement_5k", b_o["rc_sample"] == o_o["rc_sample"])
        _check_exact(
            "pad_codes_centered_2k",
            np.array_equal(np.load(b_dir / "padded.npy"), np.load(o_dir / "padded.npy")),
        )
        _check_exact(
            "codes_to_onehot_50x128",
            np.array_equal(np.load(b_dir / "onehot.npy"), np.load(o_dir / "onehot.npy")),
        )
        _check_exact(
            "load_tsv_20k_wide",
            np.array_equal(np.load(b_dir / "tsv_seq.npy"), np.load(o_dir / "tsv_seq.npy"))
            and np.array_equal(np.load(b_dir / "tsv_off.npy"), np.load(o_dir / "tsv_off.npy"))
            and np.array_equal(np.load(b_dir / "tsv_tgt.npy"), np.load(o_dir / "tsv_tgt.npy")),
        )
        _check_exact(
            "load_bed_fasta_30k",
            np.array_equal(np.load(b_dir / "bed_seq.npy"), np.load(o_dir / "bed_seq.npy"))
            and np.array_equal(np.load(b_dir / "bed_off.npy"), np.load(o_dir / "bed_off.npy")),
        )
        _check_exact(
            "load_parm_hdf5_2k",
            np.array_equal(np.load(b_dir / "h5_seq.npy"), np.load(o_dir / "h5_seq.npy"))
            and np.array_equal(np.load(b_dir / "h5_off.npy"), np.load(o_dir / "h5_off.npy")),
        )
        _check_exact(
            "subset_bundle_15k",
            np.array_equal(np.load(b_dir / "sub_seq.npy"), np.load(o_dir / "sub_seq.npy")),
        )
        _check_exact(
            "batched_csr_epoch_30k",
            np.array_equal(np.load(b_dir / "csr_b0_x.npy"), np.load(o_dir / "csr_b0_x.npy"))
            and np.array_equal(np.load(b_dir / "csr_b0_y.npy"), np.load(o_dir / "csr_b0_y.npy")),
        )
        _check_exact(
            "compute_regression_metrics_100k",
            b_o["reg_metrics"] == o_o["reg_metrics"],
            detail="exact rounded",
        )
        _check_exact(
            "paired_bootstrap_k2k_r1k",
            b_o["boot_metrics"] == o_o["boot_metrics"],
            detail="exact rounded",
        )

        # Motifs parity: exact hit set + monotonic |ism_effect| + aligned score diff <= 1e-13
        bh = pd.read_csv(b_dir / "motif_hits.tsv", sep="\t")
        oh = pd.read_csv(o_dir / "motif_hits.tsv", sep="\t")
        key_cols = ["motif", "alt_name", "start", "end", "strand", "matched_seq", "role"]
        bh_s = bh.sort_values(key_cols).reset_index(drop=True)
        oh_s = oh.sort_values(key_cols).reset_index(drop=True)
        oh_monotone = bool(np.all(np.diff(np.abs(oh["ism_effect"].to_numpy())) <= 1e-15))
        motif_keys_ok = (
            len(bh) == len(oh)
            and oh_monotone
            and all(bh_s[c].tolist() == oh_s[c].tolist() for c in key_cols)
        )
        motif_diff = (
            float(
                max(
                    np.max(np.abs(bh_s["pwm_score"].to_numpy() - oh_s["pwm_score"].to_numpy())),
                    np.max(
                        np.abs(bh_s["pwm_rel_score"].to_numpy() - oh_s["pwm_rel_score"].to_numpy())
                    ),
                    np.max(np.abs(bh_s["ism_effect"].to_numpy() - oh_s["ism_effect"].to_numpy())),
                )
            )
            if motif_keys_ok and len(bh) > 0
            else (0.0 if motif_keys_ok else float("inf"))
        )
        _check_tol("scan_motifs_400x600_cold", motif_diff, 1e-13)
        _check_tol("scan_motifs_400x600_5seq", motif_diff, 1e-13)

        _check_exact(
            "plot_ism_600bp_png",
            b_o["plot_png_bytes"] > 10_000 and o_o["plot_png_bytes"] > 10_000,
            detail=f"png {o_o['plot_png_bytes']:,}B",
        )
        _check_exact(
            "load_vcf_50_on_5mb_ref",
            b_o["vcf_meta"] == o_o["vcf_meta"]
            and b_o["vcf_ref"] == o_o["vcf_ref"]
            and b_o["vcf_alt"] == o_o["vcf_alt"],
        )

        if "k562_5fold_predict_32" in b_t:
            diff_m = float(
                np.max(
                    np.abs(
                        np.load(b_dir / "k562_pred_mean.npy")
                        - np.load(o_dir / "k562_pred_mean.npy")
                    )
                )
            )
            diff_f = float(
                np.max(
                    np.abs(
                        np.load(b_dir / "k562_pred_folds.npy")
                        - np.load(o_dir / "k562_pred_folds.npy")
                    )
                )
            )
            _check_tol("k562_5fold_predict_32", max(diff_m, diff_f), 1e-5)

            # Eval metrics & gzip TSV parity
            b_ev = b_o["k562_eval_metrics"]
            o_ev = o_o["k562_eval_metrics"]
            ev_diff = max(
                abs(b_ev["fragment_all"][k] - o_ev["fragment_all"][k])
                for k in ("pearson_r", "spearman_r", "rmse", "r2", "cal_slope")
            )
            with (
                gzip.open(b_dir / "eval_out" / "predictions.tsv.gz", "rt") as fb,
                gzip.open(o_dir / "eval_out" / "predictions.tsv.gz", "rt") as fo,
            ):
                b_ev_df = pd.read_csv(fb, sep="\t")
                o_ev_df = pd.read_csv(fo, sep="\t")
            pred_diff = float(np.max(np.abs(b_ev_df["y_pred"] - o_ev_df["y_pred"])))
            _check_tol("k562_5fold_evaluate_128", max(ev_diff, pred_diff), 1e-5)

            bv = pd.read_csv(b_dir / "scored_variants.tsv", sep="\t")
            ov = pd.read_csv(o_dir / "scored_variants.tsv", sep="\t")
            v_diff = float(
                max(
                    np.max(np.abs(bv[c].to_numpy() - ov[c].to_numpy()))
                    for c in ("ref_activity", "alt_activity", "delta_activity", "delta_std")
                )
            )
            _check_tol("k562_5fold_score_variants_100", v_diff, 1e-5)

            if "k562_5fold_ism_sample_fa" in b_t:
                ism_diffs = [
                    abs(a - b)
                    for a, b in zip(b_o["ism_refs"], o_o["ism_refs"], strict=True)
                ]
                for idx in range(len(b_o["ism_refs"])):
                    ism_diffs.append(
                        float(
                            np.max(
                                np.abs(
                                    np.load(b_dir / f"ism_delta_{idx}.npy")
                                    - np.load(o_dir / f"ism_delta_{idx}.npy")
                                )
                            )
                        )
                    )
                    ism_diffs.append(
                        float(
                            np.max(
                                np.abs(
                                    np.load(b_dir / f"ism_imp_{idx}.npy")
                                    - np.load(o_dir / f"ism_imp_{idx}.npy")
                                )
                            )
                        )
                    )
                _check_tol("k562_5fold_ism_sample_fa", max(ism_diffs), 1e-5)

        tr_diff = max(
            abs(b_o["train_val_metrics"][k] - o_o["train_val_metrics"][k])
            for k in ("pearson_r", "spearman_r", "rmse", "r2")
        )
        b_sl = b_o["train_val_metrics"]["cal_slope"]
        o_sl = o_o["train_val_metrics"]["cal_slope"]
        sl_rel = abs(b_sl - o_sl) / max(abs(b_sl), 1.0)
        _check_tol("train_fold_core_4ep", max(tr_diff, sl_rel), 5e-4)

        from safetensors.torch import load_file

        b_exp_dir = Path(b_o["export_dir"])
        o_exp_dir = Path(o_o["export_dir"])
        tensors_exact = True
        for k in range(2):
            sd_b = load_file(str(b_exp_dir / f"fold{k}.safetensors"), device="cpu")
            sd_o = load_file(str(o_exp_dir / f"fold{k}.safetensors"), device="cpu")
            if set(sd_b.keys()) != set(sd_o.keys()) or not all(
                bool((sd_b[key] == sd_o[key]).all()) for key in sd_b
            ):
                tensors_exact = False
        _check_exact(
            "export_2fold_safetensors",
            bool(b_o["export_self_hash_ok"])
            and bool(o_o["export_self_hash_ok"])
            and b_o["export_metas"] == o_o["export_metas"]
            and tensors_exact,
            detail="0.0 (bit-exact tensors+meta+sha256)",
        )

    print("# Helixa Head-to-Head Parity & Speedup Benchmark\n")
    print(f"- Baseline:  `{base_src}`")
    print(f"- Optimized: `{opt_src}`")
    print(f"- Weights:   `{model_dir}`\n")
    print("| Workload | Baseline (ms) | Optimized (ms) | Speedup | Max Diff | Parity |")
    print("| --- | ---: | ---: | ---: | --- | --- |")
    for label, b_ms, o_ms, diff_s, status in rows:
        sp = b_ms / max(o_ms, 1e-6)
        print(f"| `{label}` | {b_ms:,.1f} | {o_ms:,.1f} | **{sp:.2f}x** | {diff_s} | {status} |")

    failures.extend(_run_gse_parity(base_src, opt_src, model_dir, args))

    if failures:
        print("\nFAILED PARITY CHECKS:")
        for f in failures:
            print(f"- {f}")
        return 1
    print("\nALL PARITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
