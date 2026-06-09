"""Transformer explainability helpers for DistilBERT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.preprocess import PROJECT_ROOT


DISTILBERT_DIR = PROJECT_ROOT / "models" / "distilbert"


def require_transformer_xai_stack():
    """Import transformer explainability dependencies lazily."""
    try:
        import torch
        from bertviz import head_view
        from captum.attr import LayerIntegratedGradients
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Transformer explainability requires torch, transformers, captum, "
            "and bertviz. Install them before running this module."
        ) from exc

    return {
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
        "LayerIntegratedGradients": LayerIntegratedGradients,
        "head_view": head_view,
        "torch": torch,
    }


def load_distilbert_artifacts(model_dir: str | Path = DISTILBERT_DIR) -> tuple[Any, Any]:
    """Load a fine-tuned DistilBERT model and tokenizer."""
    stack = require_transformer_xai_stack()
    model_dir = Path(model_dir)
    tokenizer = stack["AutoTokenizer"].from_pretrained(model_dir)
    model = stack["AutoModelForSequenceClassification"].from_pretrained(model_dir)
    model.eval()
    return model, tokenizer


def predict_logits(model: Any, input_ids: Any, attention_mask: Any | None = None) -> Any:
    """Forward pass returning logits."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    return outputs.logits


def integrated_gradients_for_text(
    text: str,
    model: Any,
    tokenizer: Any,
    *,
    target_class: int = 1,
    max_len: int = 256,
    n_steps: int = 32,
) -> dict[str, Any]:
    """Calculate token attributions with Layer Integrated Gradients."""
    stack = require_transformer_xai_stack()
    torch = stack["torch"]
    LayerIntegratedGradients = stack["LayerIntegratedGradients"]

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=max_len,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)

    embedding_layer = model.get_input_embeddings()

    def forward_func(ids, mask):
        logits = predict_logits(model, ids, mask)
        return logits[:, target_class]

    lig = LayerIntegratedGradients(forward_func, embedding_layer)
    attributions, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        additional_forward_args=(attention_mask,),
        n_steps=n_steps,
        return_convergence_delta=True,
    )

    scores = attributions.sum(dim=-1).squeeze(0)
    scores = scores / torch.norm(scores)
    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
    mask = attention_mask.squeeze(0).bool()

    return {
        "tokens": np.array(tokens)[mask.cpu().numpy()].tolist(),
        "attributions": scores.detach().cpu().numpy()[mask.cpu().numpy()].tolist(),
        "convergence_delta": float(delta.detach().cpu().numpy()[0]),
        "target_class": target_class,
    }


def bertviz_head_view(
    text: str,
    tokenizer: Any,
    *,
    model_name: str = "distilbert-base-uncased",
    max_len: int = 64,
) -> Any:
    """Render BertViz attention head view for a short text."""
    stack = require_transformer_xai_stack()
    AutoModelForSequenceClassification = stack["AutoModelForSequenceClassification"]
    head_view = stack["head_view"]

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        output_attentions=True,
    )
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
    )
    outputs = model(**inputs)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    return head_view(outputs.attentions, tokens)
