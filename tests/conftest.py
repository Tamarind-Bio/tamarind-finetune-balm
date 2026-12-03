"""Shared fixtures. The smoke tests run the REAL code path (vendored BALM model with real PEFT adapters, the trainer's loop, tm.checkpoint,
the SDK's predictor runner) on a CPU in seconds, with three stand-ins for things that are gigabytes or live on the Hub:

  * the protein encoder is a tiny randomly initialised ESM (hidden size 640, one layer) and the drug encoder a tiny randomly
    initialised BERT (hidden size 384, one layer), saved in a temporary directory and named by path in the BALM config; the sizes match
    the 640 and 384 BALM hard-codes for ESM-2 150M and ChemBERTa-77M. Their tokenizers are generated from vocabularies written here;
  * the "pretrained BALM checkpoint" the config names is a state dict of a freshly built tiny BALM, placed in a fake hub cache (the
    repo id contains 'bdb' so BALM picks the BindingDB pKd bounds, as for the real one);
  * torch.backends.mps is reported unavailable: accelerate's device_map="auto" (BALM's own call) would put the encoders on the Mac's
    GPU while the loop runs on CPU.

Fixture data is generated here in code: no data file is ever committed (owner's rule).
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

AMINO = list("LAGVSERTIDPKQNFYMHWCBUZO")
ESM_VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>", *AMINO, ".", "-", "<null_1>", "<mask>"]
SMILES_CHARS = list("CNOSPFIBrcnos()=#[]+-@/\\1234567%H")
BERT_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *SMILES_CHARS]
CHECKPOINT_REPO = "BALM/bdb-tiny-test"


def make_rows(n: int = 40, seed: int = 0) -> list[tuple[str, str, float]]:
    rng = random.Random(seed)
    drugs = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "CCN(CC)CC", "c1ccncc1", "C1CCCCC1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "OCC(O)CO"]
    rows = []
    for _ in range(n):
        protein = "".join(rng.choice(AMINO[:20]) for _ in range(rng.randint(12, 30)))
        rows.append((protein, rng.choice(drugs), round(rng.uniform(3.0, 9.0), 3)))
    return rows


def write_csv(path: Path, header: list[str], rows) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _build_stack(tmp_path: Path) -> dict:
    """Tiny encoders and tokenizers on disk, a BALM yaml naming them, and a fake hub cache holding the 'pretrained' checkpoint."""
    import torch
    import yaml
    from transformers import BertConfig, BertModel, BertTokenizer, EsmConfig, EsmModel, EsmTokenizer

    protein_dir, drug_dir = tmp_path / "tiny_esm", tmp_path / "tiny_bert"
    protein_dir.mkdir()
    drug_dir.mkdir()
    (protein_dir / "vocab.txt").write_text("\n".join(ESM_VOCAB) + "\n")
    (drug_dir / "vocab.txt").write_text("\n".join(BERT_VOCAB) + "\n")
    torch.manual_seed(0)
    EsmModel(EsmConfig(vocab_size=len(ESM_VOCAB), hidden_size=640, num_hidden_layers=1, num_attention_heads=8,
                       intermediate_size=64, max_position_embeddings=64, pad_token_id=1, mask_token_id=len(ESM_VOCAB) - 1)
             ).save_pretrained(protein_dir)
    EsmTokenizer(str(protein_dir / "vocab.txt")).save_pretrained(protein_dir)
    BertModel(BertConfig(vocab_size=len(BERT_VOCAB), hidden_size=384, num_hidden_layers=1, num_attention_heads=6,
                         intermediate_size=64, max_position_embeddings=64)).save_pretrained(drug_dir)
    BertTokenizer(str(drug_dir / "vocab.txt"), do_lower_case=False).save_pretrained(drug_dir)

    config = yaml.safe_load((ROOT / "default_configs" / "balm_peft.yaml").read_text())
    config["model_configs"].update(
        checkpoint_path=CHECKPOINT_REPO, protein_model_name_or_path=str(protein_dir), drug_model_name_or_path=str(drug_dir)
    )
    config_path = tmp_path / "balm_tiny.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return {"config": config, "config_path": config_path, "protein_dir": protein_dir, "drug_dir": drug_dir}


@pytest.fixture
def stack(tmp_path, monkeypatch):
    import torch
    from huggingface_hub import constants

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    built = _build_stack(tmp_path)

    import balm_core

    # The fake hub cache: <cache>/models--BALM--bdb-tiny-test/{refs/main, snapshots/<rev>/pytorch_model.bin}
    cache = tmp_path / "hub"
    revision = "0" * 40
    snapshot = cache / "models--BALM--bdb-tiny-test" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (cache / "models--BALM--bdb-tiny-test" / "refs").mkdir()
    (cache / "models--BALM--bdb-tiny-test" / "refs" / "main").write_text(revision)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    configs = balm_core.load_configs(built["config_path"])
    from balm.models import BALM

    torch.manual_seed(1)
    torch.save(BALM(configs.model_configs).state_dict(), snapshot / "pytorch_model.bin")
    built["configs"] = configs
    return built


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """A fresh platform-style run directory; the SDK writes metrics.jsonl, checkpoints.jsonl and datasets.jsonl here."""
    directory = tmp_path / "run"
    directory.mkdir()
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(directory))
    monkeypatch.setenv("TAMARIND_METRICS_FILE", str(directory / "metrics.jsonl"))
    monkeypatch.delenv("TAMARIND_HYPERPARAMETERS", raising=False)
    monkeypatch.delenv("TAMARIND_ARTIFACT_DIR", raising=False)
    monkeypatch.chdir(ROOT)
    from tamarind.finetune import runtime

    monkeypatch.setattr(runtime, "_managed", [])
    monkeypatch.setattr(runtime, "_next_index", 0)
    return directory
