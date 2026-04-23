from __future__ import annotations

from loguru import logger

try:
    import torch
except ImportError:  # pragma: no cover - torch comes from sentence-transformers
    torch = None


def get_torch_device() -> str:
    if torch is None:
        return "cpu"

    return (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def build_sentence_transformer(model_id: str):
    from sentence_transformers import SentenceTransformer

    device = get_torch_device()
    logger.info(f"Loading SentenceTransformer '{model_id}' on device='{device}'")

    return SentenceTransformer(model_id, device=device)
