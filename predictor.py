"""BALM binding-affinity predictor: serves the models train.py registers, with the behaviour of the built-in balm-inference tool.

Port of tamarind-utils @ 902329d6f: tool_scripts/run-balm-inference.sh, run_scripts/run_balm-inference.py and
get_inputs.py balm_inference() (:18030-18036).

What the built-in does and this predictor keeps:
  * the model is rebuilt exactly as for training (BALM(configs) -> load_trained_model, which loads the PRETRAINED BALM checkpoint
    from the HF cache and merges the adapters), then EVERY weight is overwritten by the finetuned model.pth with a strict
    load_state_dict (weights_only=True). So the three Hugging Face repos are needed at predict time and are baked into the image.
  * rows with a missing protein or drug are dropped, not predicted.
  * one row per forward pass (batch size 1), no truncation.
  * the model's cosine similarity becomes a pKd with the pKd bounds BALM derives from the checkpoint's repo id; those are not in the
    weights, so they come from the sidecar written at training time.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import tamarind as tm

MODEL_FILE = "model.pth"
SIDECAR = "tamarind_sidecar.json"


def read_table(path, protein_col: str, drug_col: str):
    """get_inputs.py balm_inference(): drop rows missing the protein or the drug. `row` keeps the row's position in the upload."""
    import pandas as pd

    df = pd.read_csv(path)
    missing = [c for c in (protein_col, drug_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) {missing} not found in the uploaded CSV.\nAvailable columns: {list(df.columns)[:20]}")
    df = df.dropna(subset=[protein_col, drug_col])
    table = df[[protein_col, drug_col]].copy()
    table.columns = ["protein", "drug"]
    table.insert(0, "row", df.index.to_numpy())
    return table.reset_index(drop=True)


@tm.predictor(
    gpu="L40S",
    memory="24Gi",
    task="score",
    inputs=[
        {"name": "csvFile", "type": "file", "extension": ["csv"], "required": True, "displayName": "Sequences",
         "descr": "CSV with a protein sequence column and a drug SMILES column to predict binding affinity for."},
        {"name": "proteinColumn", "type": "text", "required": True, "displayName": "Protein Column",
         "descr": "Column in the CSV containing protein sequences."},
        {"name": "drugColumn", "type": "text", "required": True, "displayName": "Drug Column",
         "descr": "Column in the CSV containing drug SMILES."},
    ],
    outputs={"predicted": "number"},
)
class BalmPredictor:
    def load(self, artifact_dir):
        """artifact_dir is the ONE registered directory: model.pth plus tamarind_sidecar.json (config and pKd bounds)."""
        import torch

        import balm_core

        directory = Path(artifact_dir)
        weights = directory / MODEL_FILE
        if not weights.is_file():
            raise FileNotFoundError(f"finetuned BALM weights not found at {weights}")
        sidecar_path = directory / SIDECAR
        sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.is_file() else {}
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        # The config the model was TRAINED with (the sidecar stores it); the vendored default only for a model without a sidecar.
        self.configs = balm_core.load_configs(sidecar.get("config"))
        model = balm_core.build_model(self.configs, is_training=False, device=torch.device("cpu"))
        # Strict on purpose, as the built-in: a mismatched checkpoint fails the job instead of silently keeping base weights.
        # weights_only: a plain tensor state dict, and it is user-scoped data, so never unpickle arbitrary objects from it.
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.to(self.device)
        model.eval()
        self.model = model
        if "pkdLowerBound" in sidecar and "pkdUpperBound" in sidecar:
            self.pkd_lower_bound, self.pkd_upper_bound = float(sidecar["pkdLowerBound"]), float(sidecar["pkdUpperBound"])
        else:
            self.pkd_lower_bound, self.pkd_upper_bound = balm_core.pkd_bounds(self.configs)
        self.protein_tokenizer, self.drug_tokenizer = balm_core.build_tokenizers(self.configs)

    def predict(self, inputs):
        import torch

        import balm_core

        csv_file = inputs.get("csvFile") or os.environ.get("csvFile")
        if not csv_file:
            raise ValueError("No CSV: the csvFile input is required.")
        # run_balm-inference.py:25-26 reads these with these fallbacks
        protein_col = str(inputs.get("proteinColumn") or os.environ.get("proteinColumn") or "Target")
        drug_col = str(inputs.get("drugColumn") or os.environ.get("drugColumn") or "Drug")
        table = read_table(csv_file, protein_col, drug_col)
        if table.empty:
            raise ValueError(f"No rows remain after dropping entries with a missing '{protein_col}' or '{drug_col}'.")
        rows = []
        with torch.no_grad():
            for _, sample in table.iterrows():
                model_inputs = balm_core.model_inputs(
                    self.protein_tokenizer, self.drug_tokenizer, sample["protein"], sample["drug"], self.device
                )
                prediction = self.model(model_inputs)["cosine_similarity"]
                prediction = self.model.cosine_similarity_to_pkd(
                    prediction, pkd_upper_bound=self.pkd_upper_bound, pkd_lower_bound=self.pkd_lower_bound
                )
                rows.append({
                    "row": int(sample["row"]), "protein": sample["protein"], "drug": sample["drug"],
                    "predicted": prediction.item(),
                })
        return rows
