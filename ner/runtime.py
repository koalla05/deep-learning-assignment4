"""Precision and model loading shared by training, preflight and restored inference."""

from contextlib import nullcontext

import torch

from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

from .encoding import LABEL2ID, LABELS


def resolved_precision(precision):
    if precision not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError(f"unknown precision {precision!r}")
    if precision == "auto":
        if not torch.cuda.is_available():
            return "fp32"
        return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    if precision != "fp32" and not torch.cuda.is_available():
        raise ValueError(f"{precision} requires a CUDA GPU; use fp32 for a CPU check")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("this GPU does not support bf16; use fp16 or fp32")
    return precision


def autocast(device, precision):
    precision = resolved_precision(precision)
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def pretrained_label_rows(config):
    """Rows of an existing NER head that already predict our labels, else None.

    A plain encoder has generic LABEL_k names, so it keeps a freshly initialised head.
    """
    source = {str(name).upper(): int(i) for name, i in (config.label2id or {}).items()}
    if not all(label in source for label in LABELS):
        return None
    return [source[label] for label in LABELS]


def keep_head_rows(model, rows):
    """Shrink a token-classification head to `rows`, keeping their trained weights."""
    old = model.classifier
    if not isinstance(old, torch.nn.Linear):
        raise TypeError(f"cannot reuse a {type(old).__name__} classification head")
    new = torch.nn.Linear(old.in_features, len(rows), bias=old.bias is not None)
    index = torch.tensor(rows)
    with torch.no_grad():
        new.weight.copy_(old.weight[index])
        if old.bias is not None:
            new.bias.copy_(old.bias[index])
    model.classifier = new.to(old.weight.device, old.weight.dtype)
    model.num_labels = len(rows)
    model.config.id2label = dict(enumerate(LABELS))
    model.config.label2id = dict(LABEL2ID)
    return model


def load_initial_model(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("NER requires a fast tokenizer with character offsets")
    rows = pretrained_label_rows(AutoConfig.from_pretrained(cfg.model, revision=cfg.revision))
    if rows is not None:
        # A checkpoint already fine-tuned for NER (e.g. with PER/ORG/MISC too): keep its LOC rows.
        model = AutoModelForTokenClassification.from_pretrained(
            cfg.model, revision=cfg.revision, dtype=torch.float32
        )
        return keep_head_rows(model, rows), tokenizer
    model = AutoModelForTokenClassification.from_pretrained(
        cfg.model,
        revision=cfg.revision,
        # AMP casts operations; trainable weights must stay float32 even for FP16 checkpoints.
        dtype=torch.float32,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID,
    )
    return model, tokenizer


def configure_model(model, cfg):
    if cfg.freeze_embeddings:
        for name, parameter in model.named_parameters():
            if "embeddings" in name:
                parameter.requires_grad = False
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
