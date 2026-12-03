"""The BALM construction sequence shared by training and prediction.

tamarind-utils @ 902329d6f: run_scripts/run_balm-finetune.py:48-60,80 and run_scripts/run_balm-inference.py:34-61 build the
model the same way: Configs -> BALM(model_configs) -> load_trained_model (downloads the pretrained BALM checkpoint named in the
config from the HF cache, merges the PEFT adapters, freezes everything but the projections when training) -> tokenizers. Training
saves model.state_dict() of that model; the predictor rebuilds the same graph and overwrites every weight with it (strict).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from balm import common_utils
from balm.configs import Configs
from balm.models import BALM
from balm.models.utils import load_pretrained_pkd_bounds, load_trained_model

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "default_configs" / "balm_peft.yaml"


def config_dict(source: str | Path | Mapping[str, Any] | None = None) -> dict:
    """The BALM config as plain data: a yaml path, an already-loaded dict (the sidecar stores one), or the vendored default."""
    if isinstance(source, Mapping):
        return dict(source)
    return common_utils.load_yaml(str(source or DEFAULT_CONFIG))


def load_configs(source: str | Path | Mapping[str, Any] | None = None) -> Configs:
    return Configs(**config_dict(source))


def build_model(configs: Configs, is_training: bool, device: torch.device):
    model = BALM(configs.model_configs)
    model = load_trained_model(model, configs.model_configs, is_training=is_training)
    model.to(device)
    return model


def build_tokenizers(configs: Configs):
    protein = AutoTokenizer.from_pretrained(configs.model_configs.protein_model_name_or_path)
    drug = AutoTokenizer.from_pretrained(configs.model_configs.drug_model_name_or_path)
    return protein, drug


def pkd_bounds(configs: Configs) -> tuple[float, float]:
    """(lower, upper). BALM hard-codes them by the substring 'bdb' / 'leakypdb' / 'mpro' in the checkpoint's repo id
    (balm/models/utils.py load_pretrained_pkd_bounds) and does not store them in the weights, so the sidecar carries them."""
    return load_pretrained_pkd_bounds(configs.model_configs.checkpoint_path)


def model_inputs(protein_tokenizer, drug_tokenizer, protein: str, drug: str, device: torch.device, labels=None) -> dict:
    """One row as the model takes it: batch size 1, no truncation, no padding (both scripts do exactly this)."""
    protein_inputs = protein_tokenizer(protein, return_tensors="pt").to(device)
    drug_inputs = drug_tokenizer(drug, return_tensors="pt").to(device)
    inputs = {
        "protein_input_ids": protein_inputs["input_ids"],
        "protein_attention_mask": protein_inputs["attention_mask"],
        "drug_input_ids": drug_inputs["input_ids"],
        "drug_attention_mask": drug_inputs["attention_mask"],
    }
    if labels is not None:
        inputs["labels"] = labels
    return inputs
