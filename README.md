# BALM Binding Affinity Finetuning

Finetune BALM, a binding-affinity model that joins a protein language model (ESM-2 150M) and a chemical language model
(ChemBERTa-77M) through learned projections, on your own protein-ligand measurements, on Tamarind. Watch the loss and validation
Spearman per epoch, compare runs in Experiments, and run the trained model on new pairs. Open source; fork it to change the training.

## What it trains

A CSV with one row per protein-ligand pair: a protein sequence column, a drug SMILES column and a label column on the pKd scale
(pKd, pKi and similar; the pretrained model maps labels from 2 to 10 onto its output range, and labels outside saturate). Rows missing
any of the three values are dropped. Only the projection layers and the poolers are trained (the encoders are frozen under LoKr
and LoHa adapters that are merged into the weights first), starting from the public pretrained BALM checkpoint. Example:

```
protein,drug,pKi
MKTAYIAKQRQISFVKSHFSRQ,CC(=O)Nc1ccc(O)cc1,6.3
```

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `csvFile` | file (csv) | required | Training table |
| `proteinColumn` | text | required | Column holding protein sequences |
| `drugColumn` | text | required | Column holding drug SMILES |
| `labelColumn` | text | required | Column holding the label |
| `epochs` (hyperparameter) | int, 1 to 100 | 10 | Training epochs |

The built-in balm-finetune form has no hyperparameters. `epochs` is the one value its script reads from the settings (default 10),
so it is the only one declared here. Learning rate (1e-3, from `default_configs/balm_peft.yaml`), batch size (1: one optimizer step
per row), the 80/20 split (`random_state=42`) and the adapter ranks are fixed, as in the built-in tool. Run time is rows x epochs
on one L40S and was not measured; the timeout is the platform maximum, 24 h (the built-in tool had no limit), and the 100-epoch cap
is a guess, not a measurement.

## What it reports

Per epoch: `train/loss` (cosine MSE averaged over the rows), `val/spearman`, `train/lr` (constant), `epoch`. A step-less summary
`final/val_spearman` and `final/best_epoch` at the end.

**Objective: `val/spearman`, maximised**, which is what the training script already selects on. A checkpoint is recorded on every epoch
that improves it, so the registered model is the best epoch. **There is no held-out test set**: the same random 20% selects the epoch
and is the reported score, so `val/spearman` is optimistic. Datasets: train (80%) and validation (20%) fingerprints.

## Serving the model

`@tm.predictor` (`predictor.py`): inputs `csvFile`, `proteinColumn`, `drugColumn`; output `predictions.csv` with `predicted`
(pKd) plus `row` (the row's position in the upload), `protein` and `drug`. Rows missing a protein or drug are dropped, not predicted
(the built-in does the same). It rebuilds the model from the pretrained BALM checkpoint (so all three Hugging Face repos are in the
image) and overwrites every weight with your `model.pth`, strictly. The pKd bounds BALM derives from the checkpoint's repo name are
not in the weights, so they are stored in the model's sidecar, together with the config the graph is built from.
Serves models trained by this tool; the built-in balm-inference cannot read them (the artifact is a sub-directory).

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **Reporting** (the point of this repo): the built-in registers `eval_spearmanr` of the best epoch and nothing live.
- **One checkpoint per improving epoch** (about 1 GB each; the SDK keeps the best, the previous and the newest) instead of one save at
  the end. The model is the same best-Spearman epoch.
- `epochs` is declared as a hyperparameter with bounds 1 to 100; the built-in form did not expose it.
- `out/history.json` and `out/training_history.png` are not written: the run page draws its curves from `metrics.jsonl`.
- The three Hugging Face repos come from the public hub at pinned revisions with sha256 checks (the built-in staged them from a
  private bucket and also baked them); `HF_HUB_OFFLINE=1`.
- `tamarind_sidecar.json` is new (config, pKd bounds, repos, best epoch). The predictor additionally returns a `row` column.
- Base image `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` with exact pins (the built-in used a Miniconda Python 3.10 with torch 2.6.0
  and unpinned packages). Resources L40S / 24Gi / 3 CPU as the built-in.

## Known defects, not fixed (a faithful port)

- **One optimizer step per row** (batch size 1) at a constant learning rate 1e-3, AdamW, no scheduler, no clipping, no reshuffling:
  the config's `training_configs` (batch 8, 150 epochs, patience 75) and its warm-up and gradient accumulation are not used
  (`run_balm-finetune.py:84-118` in tamarind-utils).
- **The selection set is the reported set** (above).
- Labels are rescaled by BindingDB's pKd bounds (2.0 to 10.0); labels outside saturate the cosine target. Nothing checks the range.
- No truncation of long inputs on either side (the config names 1024 and 512 but nothing applies them).
- The projection layers' random initialisation is not seeded; training is not reproducible run to run.

## Upstream and licences

- Code: meyresearch/BALM at `01b8e8d463aca076e3f95e42eb9118cc1c2d928a`, **MIT** (vendored in `balm/`, licence in
  `third_party/BALM-LICENSE-MIT.txt`).
- Weights, baked at build time from the Hugging Face Hub (not committed here):
  - `BALM/bdb-cleaned-r-esm-lokr-chemberta-loha-cosinemse` @ `3909a3f4...`: **licence not stated** (no licence tag, no model card).
  - `facebook/esm2_t30_150M_UR50D` (now `biohub/esm2_t30_150M_UR50D`) @ `a695f604...`: **MIT** (Hub licence tag).
  - `DeepChem/ChemBERTa-77M-MTR` @ `66b895ca...`: **licence not stated** (no licence tag).
  Confirm the two unstated licences with their authors before this repository or an image is made public.

## Develop locally (CPU, no Docker)

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -r dev/requirements-ci.txt
.venv/bin/python -m pytest tests -q
```

The tests generate their fixtures in code and use tiny randomly initialised encoders and a fake hub cache in place of the 1.2 GB of
real weights. To check a run's output by hand:

```bash
python dev/check_conformance.py tamarind_run --objective val/spearman:max --require-file tamarind_sidecar.json \
  --require-file model.pth --source train.py predictor.py
```

`dev/bake_weights.py` is what the Dockerfile runs to fetch the three repos. `tm_track.py` and `dev/check_conformance.py` are shared
across the Tamarind finetuning repos and identical in each.
