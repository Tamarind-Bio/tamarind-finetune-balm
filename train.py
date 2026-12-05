"""BALM protein-ligand binding affinity: finetune the BALM projection layers on (protein, SMILES, affinity) rows, reporting through tm_track.

Port of the built-in balm-finetune (tamarind-utils @ 902329d6f: tool_scripts/run-balm-finetune.sh, run_scripts/run_balm-finetune.py,
get_inputs.py balm_finetune() :18022-18028). The loop below is that script's loop, line for line: one optimizer step per row at a
fixed learning rate, an 80/20 split with random_state=42, the best epoch by validation Spearman shipped. The model code is
meyresearch/BALM (MIT), vendored in balm/. The predictor is in predictor.py.

What is added: tm.log per epoch, a tm.checkpoint on every epoch that improves validation Spearman (the built-in kept the best state
in memory and saved once), tm.log_dataset for the two splits, and the sidecar the predictor needs.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import tamarind as tm

import tm_track

MODEL_FILE = "model.pth"
SIDECAR_FORMAT = "balm-finetune/1"


@tm.training_run(
    gpu="L40S",
    memory="24Gi",
    cpu=3,
    timeout_hours=24,
    hyperparameters={
        "epochs": tm.Int(
            10, 1, 100,
            description="Training epochs. One optimizer step per training row at a fixed learning rate (1e-3), so run time is "
                        "rows x epochs.",
        ),
    },
    objective=("val/spearman", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/spearman"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/spearman"},
        {"type": "scatter", "metric": "val/spearman", "x": "epochs"},
    ],
)
def main():
    hp = tm.hyperparameters()
    run_job(JobConfig.from_environment(hp))


def _env(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    text = raw.strip()
    return default if text in ("", "None", "null") else text


@dataclass
class JobConfig:
    csv_file: str
    protein_column: str = "Target"
    drug_column: str = "Drug"
    label_column: str = "Y"
    epochs: int = 10
    config: str | None = None  # a BALM yaml; the vendored default_configs/balm_peft.yaml when None (the built-in's `configPath`)

    @classmethod
    def from_environment(cls, hp: dict) -> JobConfig:
        csv_file = _env("csvFile")
        if not csv_file:
            raise ValueError("No training CSV: the csvFile input is required.")
        return cls(
            csv_file=csv_file,
            # run_balm-finetune.py:38-44 reads these three with these fallbacks
            protein_column=_env("proteinColumn", "Target"),
            drug_column=_env("drugColumn", "Drug"),
            label_column=_env("labelColumn", "Y"),
            epochs=int(hp["epochs"]),
            config=_env("configPath"),
        )


def load_table(cfg: JobConfig):
    """get_inputs.py balm_finetune(): drop rows missing the protein, the drug or the label; then run_balm-finetune.py:44-47."""
    import pandas as pd

    df = pd.read_csv(cfg.csv_file)
    missing = [c for c in (cfg.protein_column, cfg.drug_column, cfg.label_column) if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) {missing} not found in the uploaded CSV.\nAvailable columns: {list(df.columns)[:20]}")
    df = df.dropna(subset=[cfg.protein_column, cfg.drug_column, cfg.label_column])
    df = df[[cfg.protein_column, cfg.drug_column, cfg.label_column]]
    df.columns = ["protein", "drug", "label"]
    return df


def split_table(df):
    """The 80/20 split, fixed seed (run_balm-finetune.py:48-50). The same 20% selects the epoch and is the reported score."""
    from sklearn.model_selection import train_test_split

    train, valid = train_test_split(df, test_size=0.2, random_state=42)
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def run_job(cfg: JobConfig, *, sidecar_extra: dict | None = None) -> None:
    import torch
    from torch.optim import AdamW

    import balm_core
    from balm.metrics import get_spearman

    my_train, my_valid = split_table(load_table(cfg))
    if len(my_train) < 10:
        print(
            f"WARNING: training set has only {len(my_train)} rows after the 80/20 split. "
            "Models trained on <10 examples produce unreliable validation metrics; "
            "consider gathering more data before relying on this model."
        )
    tm_track.log_dataset_safe(my_train, role="train", name="train (80%, seed 42)")
    tm_track.log_dataset_safe(my_valid, role="validation", name="validation (20%, seed 42)")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    config_data = balm_core.config_dict(cfg.config)
    configs = balm_core.load_configs(config_data)
    model = balm_core.build_model(configs, is_training=True, device=device)
    # The pretrained BALM checkpoint build_model loaded, not the two backbones it was itself built from.
    tm.base_model(configs.model_configs.checkpoint_path)
    pkd_lower_bound, pkd_upper_bound = balm_core.pkd_bounds(configs)
    protein_tokenizer, drug_tokenizer = balm_core.build_tokenizers(configs)

    def add_cosine_similarity(example, pkd_upper_bound, pkd_lower_bound):
        example["cosine_similarity"] = (example["label"] - pkd_lower_bound) / (pkd_upper_bound - pkd_lower_bound) * 2 - 1
        return example

    my_train = my_train.apply(lambda x: add_cosine_similarity(x, pkd_upper_bound, pkd_lower_bound), axis=1)
    my_valid = my_valid.apply(lambda x: add_cosine_similarity(x, pkd_upper_bound, pkd_lower_bound), axis=1)

    optimizer = AdamW(
        params=[param for name, param in model.named_parameters()],
        lr=configs.model_configs.model_hyperparameters.learning_rate,
    )

    # What the predictor needs and the weights do not carry (CONTRACT section 4): the whole config the graph is built from,
    # the pKd bounds BALM derives from a substring of the checkpoint's repo id, and the HF repos that must be in the image.
    sidecar = {
        "format": SIDECAR_FORMAT,
        "config": config_data,  # the yaml as loaded, not configs.model_dump(): BALM's pydantic defaults (min_delta=0.005 typed int) do not re-validate
        "pkdLowerBound": pkd_lower_bound,
        "pkdUpperBound": pkd_upper_bound,
        "checkpointRepo": configs.model_configs.checkpoint_path,
        "proteinModel": configs.model_configs.protein_model_name_or_path,
        "drugModel": configs.model_configs.drug_model_name_or_path,
        "epochs": cfg.epochs,
        **(sidecar_extra or {}),
    }

    history = []
    best_spearman = -float("inf")
    best_state = None
    best_epoch = None
    start = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0

        for _, sample in my_train.iterrows():
            labels = torch.tensor([sample["cosine_similarity"]], dtype=torch.float32).to(device)
            inputs = balm_core.model_inputs(protein_tokenizer, drug_tokenizer, sample["protein"], sample["drug"], device, labels)

            outputs = model(inputs)
            loss = outputs["loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(my_train)

        model.eval()
        val_predictions = []
        val_labels = []
        with torch.no_grad():
            for _, sample in my_valid.iterrows():
                inputs = balm_core.model_inputs(protein_tokenizer, drug_tokenizer, sample["protein"], sample["drug"], device)
                prediction = model(inputs)["cosine_similarity"]
                prediction = model.cosine_similarity_to_pkd(prediction, pkd_upper_bound=pkd_upper_bound, pkd_lower_bound=pkd_lower_bound)
                val_predictions.append(prediction.item())
                val_labels.append(sample["label"])

        spearman = get_spearman(torch.tensor(val_labels), torch.tensor(val_predictions))
        # get_spearman returns a plain float (NaN) instead of a tensor when it can't rank, e.g. a
        # one-row validation split or constant labels.
        sp = float(spearman)

        history.append({"epoch": epoch + 1, "loss": avg_loss, "eval_spearmanr": sp})
        print(f"Epoch [{epoch + 1}/{cfg.epochs}], Loss: {avg_loss:.4f}, Spearman: {sp:.4f}")

        # --- reporting (the only lines this port adds to the loop) ---
        step = epoch + 1
        metrics = {
            "train/loss": avg_loss,
            "val/spearman": sp,  # NaN is dropped by tm_track.numeric, as the built-in's NaN never wins the comparison below
            "train/lr": optimizer.param_groups[0]["lr"],
            "epoch": step,
        }
        tm_track.log(metrics, step=step)

        if sp > best_spearman:
            best_spearman = sp
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tm_track.save_checkpoint(
                step, metrics, lambda path, state=best_state: _save_weights(state, path),
                sidecar={**sidecar, "bestEpoch": best_epoch, "valSpearman": sp},
            )

    print("Training complete! Time taken: ", time.time() - start)

    if best_state is not None:
        print(f"Loading best model from epoch {best_epoch} (Spearman={best_spearman:.4f}) before saving.")
    else:
        print("WARNING: no epoch produced a valid Spearman; saving final-epoch state.")
        # No checkpoint was recorded, so the platform registers the artifact directory: it must hold the complete artifact.
        artifact = tm.artifact_dir()
        _save_weights({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, artifact)
        tm_track.write_sidecar(artifact, {**sidecar, "bestEpoch": None, "valSpearman": None})
    if best_epoch is not None:
        tm_track.log({"final/val_spearman": best_spearman, "final/best_epoch": best_epoch})  # step-less: the run's summary


def _save_weights(state: dict, directory: Path) -> None:
    import torch

    Path(directory).mkdir(parents=True, exist_ok=True)
    torch.save(state, Path(directory) / MODEL_FILE)  # a plain tensor state dict, as the built-in saves (and loads weights_only)


if __name__ == "__main__":
    sys.exit(main())
