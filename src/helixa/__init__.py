"""Helixa: lightweight fragment-native deep learning for human promoter activity."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from helixa._constants import ADAPTOR_3P, ADAPTOR_5P, SEQ_LEN
    from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
    from helixa.data import (
        BatchedCSRFragmentDataset,
        CSRDatasetBundle,
        load_bed_fasta_dataset,
        load_csr_dir,
        load_dataset,
        load_parm_hdf5,
        load_tsv_dataset,
    )
    from helixa.encoding import (
        encode_wrapped_seq_to_uint8,
        pad_codes_centered,
        read_fasta,
        sanitize_header,
        write_fasta,
    )
    from helixa.eval import (
        compute_regression_metrics,
        evaluate_test_fold,
        paired_cluster_bootstrap_pearson,
    )
    from helixa.export import export_checkpoints_to_hf_bundle
    from helixa.hub import MODEL_REGISTRY, list_registered_models
    from helixa.ism import ISMResult, compute_ism, load_ism_dir, run_mutagenesis_fasta
    from helixa.model import (
        HelixaEnsemble,
        HelixaModel,
        HelixaNet,
        count_parameters,
        resolve_device_and_amp,
    )
    from helixa.motifs import (
        MotifPWM,
        fetch_jaspar_human_core,
        load_jaspar_motifs,
        load_meme_motifs,
        load_motifs,
        scan_ism_with_motifs,
    )
    from helixa.plot import plot_ism, plot_training_curves, plot_validation_scatter
    from helixa.predict import predict_fasta, predict_sequences, score_variants
    from helixa.train import TrainConfig, train_kfold, train_single_fold
    from helixa.version import __version__

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ADAPTOR_3P": ("helixa._constants", "ADAPTOR_3P"),
    "ADAPTOR_5P": ("helixa._constants", "ADAPTOR_5P"),
    "BatchedCSRFragmentDataset": ("helixa.data", "BatchedCSRFragmentDataset"),
    "CSRDatasetBundle": ("helixa.data", "CSRDatasetBundle"),
    "FoldMetadata": ("helixa.config", "FoldMetadata"),
    "HelixaArchConfig": ("helixa.config", "HelixaArchConfig"),
    "HelixaEnsemble": ("helixa.model", "HelixaEnsemble"),
    "HelixaEnsembleConfig": ("helixa.config", "HelixaEnsembleConfig"),
    "HelixaModel": ("helixa.model", "HelixaModel"),
    "HelixaNet": ("helixa.model", "HelixaNet"),
    "ISMResult": ("helixa.ism", "ISMResult"),
    "MODEL_REGISTRY": ("helixa.hub", "MODEL_REGISTRY"),
    "MotifPWM": ("helixa.motifs", "MotifPWM"),
    "SEQ_LEN": ("helixa._constants", "SEQ_LEN"),
    "TrainConfig": ("helixa.train", "TrainConfig"),
    "__version__": ("helixa.version", "__version__"),
    "compute_ism": ("helixa.ism", "compute_ism"),
    "compute_regression_metrics": ("helixa.eval", "compute_regression_metrics"),
    "count_parameters": ("helixa.model", "count_parameters"),
    "encode_wrapped_seq_to_uint8": ("helixa.encoding", "encode_wrapped_seq_to_uint8"),
    "evaluate_test_fold": ("helixa.eval", "evaluate_test_fold"),
    "export_checkpoints_to_hf_bundle": ("helixa.export", "export_checkpoints_to_hf_bundle"),
    "fetch_jaspar_human_core": ("helixa.motifs", "fetch_jaspar_human_core"),
    "list_registered_models": ("helixa.hub", "list_registered_models"),
    "load_bed_fasta_dataset": ("helixa.data", "load_bed_fasta_dataset"),
    "load_csr_dir": ("helixa.data", "load_csr_dir"),
    "load_dataset": ("helixa.data", "load_dataset"),
    "load_ism_dir": ("helixa.ism", "load_ism_dir"),
    "load_jaspar_motifs": ("helixa.motifs", "load_jaspar_motifs"),
    "load_meme_motifs": ("helixa.motifs", "load_meme_motifs"),
    "load_motifs": ("helixa.motifs", "load_motifs"),
    "load_parm_hdf5": ("helixa.data", "load_parm_hdf5"),
    "load_tsv_dataset": ("helixa.data", "load_tsv_dataset"),
    "pad_codes_centered": ("helixa.encoding", "pad_codes_centered"),
    "paired_cluster_bootstrap_pearson": ("helixa.eval", "paired_cluster_bootstrap_pearson"),
    "plot_ism": ("helixa.plot", "plot_ism"),
    "plot_training_curves": ("helixa.plot", "plot_training_curves"),
    "plot_validation_scatter": ("helixa.plot", "plot_validation_scatter"),
    "predict_fasta": ("helixa.predict", "predict_fasta"),
    "predict_sequences": ("helixa.predict", "predict_sequences"),
    "read_fasta": ("helixa.encoding", "read_fasta"),
    "resolve_device_and_amp": ("helixa.model", "resolve_device_and_amp"),
    "run_mutagenesis_fasta": ("helixa.ism", "run_mutagenesis_fasta"),
    "sanitize_header": ("helixa.encoding", "sanitize_header"),
    "scan_ism_with_motifs": ("helixa.motifs", "scan_ism_with_motifs"),
    "score_variants": ("helixa.predict", "score_variants"),
    "train_kfold": ("helixa.train", "train_kfold"),
    "train_single_fold": ("helixa.train", "train_single_fold"),
    "write_fasta": ("helixa.encoding", "write_fasta"),
}

__all__ = [
    "ADAPTOR_3P",
    "ADAPTOR_5P",
    "BatchedCSRFragmentDataset",
    "CSRDatasetBundle",
    "FoldMetadata",
    "HelixaArchConfig",
    "HelixaEnsemble",
    "HelixaEnsembleConfig",
    "HelixaModel",
    "HelixaNet",
    "ISMResult",
    "MODEL_REGISTRY",
    "MotifPWM",
    "SEQ_LEN",
    "TrainConfig",
    "__version__",
    "compute_ism",
    "compute_regression_metrics",
    "count_parameters",
    "encode_wrapped_seq_to_uint8",
    "evaluate_test_fold",
    "export_checkpoints_to_hf_bundle",
    "fetch_jaspar_human_core",
    "list_registered_models",
    "load_bed_fasta_dataset",
    "load_csr_dir",
    "load_dataset",
    "load_ism_dir",
    "load_jaspar_motifs",
    "load_meme_motifs",
    "load_motifs",
    "load_parm_hdf5",
    "load_tsv_dataset",
    "pad_codes_centered",
    "paired_cluster_bootstrap_pearson",
    "plot_ism",
    "plot_training_curves",
    "plot_validation_scatter",
    "predict_fasta",
    "predict_sequences",
    "read_fasta",
    "resolve_device_and_amp",
    "run_mutagenesis_fasta",
    "sanitize_header",
    "scan_ism_with_motifs",
    "score_variants",
    "train_kfold",
    "train_single_fold",
    "write_fasta",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'helixa' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
