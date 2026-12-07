"""Helixa: lightweight fragment-native deep learning for human promoter activity."""

from __future__ import annotations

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
    ADAPTOR_3P,
    ADAPTOR_5P,
    SEQ_LEN,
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
