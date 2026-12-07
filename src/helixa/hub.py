"""Hugging Face Hub resolution and built-in model alias registry for Helixa."""

from __future__ import annotations

from pathlib import Path

DEFAULT_GITHUB_REPO: str = "allthingsgenome/helixa"

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "k562": {
        "repo_id": "allthingsgenome/helixa-k562",
        "cell_type": "K562",
        "description": (
            "5-fold K562 promoter activity ensemble trained on GSE301246 v2_MH4 "
            "(517,143 params/fold, safetensors)"
        ),
    },
}


def list_registered_models() -> list[dict[str, str]]:
    """Return metadata entries for all built-in model shorthand aliases."""
    return [{"alias": alias, **meta} for alias, meta in MODEL_REGISTRY.items()]


def resolve_model_source(
    model_id_or_path: str | Path,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve a local path, built-in alias (e.g. ``k562``), or HF Hub repo ID to a local Path."""
    local = Path(model_id_or_path)
    if local.exists():
        return local

    key = str(model_id_or_path).strip()
    lower = key.lower()
    if lower in MODEL_REGISTRY:
        repo_id = MODEL_REGISTRY[lower]["repo_id"]
    elif "/" in key:
        repo_id = key
    else:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(
            f"Unknown model alias or missing local path '{model_id_or_path}'. "
            f"Pass a local directory, a Hugging Face repo ID ('org/repo'), "
            f"or a built-in alias ({available})."
        )

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        allow_patterns=["config.json", "*.safetensors", "checksums.sha256", "README.md"],
    )
    return Path(downloaded)
