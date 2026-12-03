"""CPU smoke: the real training loop and predictor on a tiny stand-in stack (conftest.py), the conformance checker, and the
trainer-versus-predictor comparison that ties the two together."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT, make_rows, write_csv

import train as train_module

CHECKER = ROOT / "dev" / "check_conformance.py"


def _checker():
    spec = importlib.util.spec_from_file_location("check_conformance", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _train(run_dir, tmp_path, stack, rows, *, epochs=3):
    csv_path = write_csv(tmp_path / "data.csv", ["Seq", "Smi", "pKd", "unused"], [(p, d, y, "x") for p, d, y in rows])
    cfg = train_module.JobConfig(
        csv_file=str(csv_path), protein_column="Seq", drug_column="Smi", label_column="pKd", epochs=epochs,
        config=str(stack["config_path"]),
    )
    train_module.run_job(cfg)
    return csv_path, cfg


def _registered_dir(run_dir: Path) -> Path:
    chosen = _checker().chosen_checkpoint(_jsonl(run_dir / "checkpoints.jsonl"), ("val/spearman", "max"), run_dir)
    assert chosen is not None
    return Path(chosen[0])


@pytest.fixture
def trained(run_dir, tmp_path, stack):
    csv_path, cfg = _train(run_dir, tmp_path, stack, make_rows(40))
    return run_dir, csv_path, cfg


def test_training_reports_what_the_platform_reads(trained):
    run_dir, _, _ = trained
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/spearman:max",
         "--require-file", "tamarind_sidecar.json", "--require-file", "model.pth", "--source", "train.py", "predictor.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr

    metrics = _jsonl(run_dir / "metrics.jsonl")
    curve = [m for m in metrics if "step" in m]
    assert [m["step"] for m in curve if "train/loss" in m] == [1, 2, 3]
    for name in ("train/loss", "val/spearman", "train/lr", "epoch"):
        assert all(name in m for m in curve), name
    assert all(m["train/lr"] == pytest.approx(0.001) for m in curve)  # the built-in's constant learning rate
    assert any("step" not in m and "final/val_spearman" in m for m in metrics)
    datasets = {d["role"]: d["rows"] for d in _jsonl(run_dir / "datasets.jsonl")}
    assert datasets == {"train": 32, "validation": 8}  # 80/20 of 40, and no test split


def test_the_registered_checkpoint_is_the_best_validation_epoch_and_carries_everything_the_predictor_needs(trained):
    run_dir, _, _ = trained
    spearmans = {m["step"]: m["val/spearman"] for m in _jsonl(run_dir / "metrics.jsonl") if "val/spearman" in m and "step" in m}
    directory = _registered_dir(run_dir)
    records = _jsonl(run_dir / "checkpoints.jsonl")
    chosen = [r for r in records if r["path"] == str(directory)][-1]
    assert chosen["metrics"]["val/spearman"] == max(spearmans.values())  # selection by validation Spearman, strict improvement
    sidecar = json.loads((directory / "tamarind_sidecar.json").read_text())
    assert sidecar["pkdLowerBound"] == pytest.approx(1.999999995657055) and sidecar["pkdUpperBound"] == 10.0
    assert sidecar["config"]["model_configs"]["protein_fine_tuning_type"] == "lokr"  # the full config, enums as strings
    assert sidecar["checkpointRepo"] == "BALM/bdb-tiny-test" and sidecar["bestEpoch"] == chosen["step"]
    assert (directory / "model.pth").is_file()


def _serve(sdk_predict, directory, csv_path, out, protein="Seq", drug="Smi"):
    sdk_predict.run("predictor.py:BalmPredictor", weights_dir=directory,
                    inputs={"csvFile": str(csv_path), "proteinColumn": protein, "drugColumn": drug}, out=out)
    return list(csv.DictReader(out.open()))


def test_predictor_reproduces_the_trainers_validation_score(trained, stack, tmp_path):
    """The registered weights are the best epoch's. Serving them on that epoch's validation rows must give the validation Spearman
    the trainer logged at the same step: the predictor rebuilds the model, overwrites it with model.pth and converts to pKd the way
    the training loop evaluated it."""
    import torch
    from tamarind.finetune import predict as sdk_predict

    from balm.metrics import get_spearman

    run_dir, _, cfg = trained
    _, valid = train_module.split_table(train_module.load_table(cfg))
    valid_csv = write_csv(tmp_path / "valid.csv", ["Seq", "Smi"], valid[["protein", "drug"]].values.tolist())
    directory = _registered_dir(run_dir)
    got = _serve(sdk_predict, directory, valid_csv, tmp_path / "p.csv")
    assert len(got) == len(valid) == 8
    predicted = torch.tensor([float(r["predicted"]) for r in got])
    best = [r for r in _jsonl(run_dir / "checkpoints.jsonl") if r["path"] == str(directory)][-1]["metrics"]["val/spearman"]
    assert float(get_spearman(torch.tensor(valid["label"].tolist()), predicted)) == pytest.approx(best, abs=1e-5)


def test_predictor_drops_incomplete_rows_keeps_row_numbers_and_reads_the_sidecar_bounds(trained, tmp_path):
    from tamarind.finetune import predict as sdk_predict

    run_dir, _, _ = trained
    directory = _registered_dir(run_dir)
    rows = [("ACDEFGHIK", "CCO"), ("LMNPQRST", ""), ("", "c1ccccc1"), ("VWYACDE", "CCN(CC)CC")]
    csv_path = write_csv(tmp_path / "in.csv", ["Seq", "Smi"], rows)
    got = _serve(sdk_predict, directory, csv_path, tmp_path / "p.csv")
    assert [(r["row"], r["protein"], r["drug"]) for r in got] == [("0", "ACDEFGHIK", "CCO"), ("3", "VWYACDE", "CCN(CC)CC")]
    assert all(1.99 < float(r["predicted"]) < 10.01 for r in got)  # inside the BindingDB pKd range the sidecar carries

    # the pKd bounds come from the sidecar: change them and the prediction is rescaled (pKd = (cos + 1) / 2 * range + lower)
    sidecar_path = directory / "tamarind_sidecar.json"
    sidecar = json.loads(sidecar_path.read_text())
    sidecar.update(pkdLowerBound=0.0, pkdUpperBound=100.0)
    sidecar_path.write_text(json.dumps(sidecar))
    rescaled = _serve(sdk_predict, directory, csv_path, tmp_path / "p2.csv")
    cosine = [(float(r["predicted"]) - 1.999999995657055) / (10.0 - 1.999999995657055) * 2 - 1 for r in got]
    for r, c in zip(rescaled, cosine):
        assert float(r["predicted"]) == pytest.approx((c + 1) / 2 * 100.0, abs=1e-3)


def test_predictor_load_is_strict(trained):
    import torch

    import predictor

    run_dir, _, _ = trained
    directory = _registered_dir(run_dir)
    state = torch.load(directory / "model.pth", weights_only=True)
    state.pop(next(iter(state)))
    torch.save(state, directory / "model.pth")
    with pytest.raises(RuntimeError, match="Missing key"):
        predictor.BalmPredictor().load(directory)


def test_no_valid_validation_spearman_ships_the_final_state_in_the_artifact_directory(run_dir, tmp_path, stack):
    """Constant labels make Spearman NaN every epoch: the built-in saves the final-epoch state (with a warning). No checkpoint is recorded,
    so the artifact directory is what registers and must hold the complete artifact."""
    rows = [(p, d, 5.0) for p, d, _ in make_rows(40)]
    _train(run_dir, tmp_path, stack, rows, epochs=1)
    assert not (run_dir / "checkpoints.jsonl").exists() or not (run_dir / "checkpoints.jsonl").read_text().strip()
    artifact = run_dir / "model"
    assert (artifact / "model.pth").is_file() and (artifact / "tamarind_sidecar.json").is_file()
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/spearman:max",
         "--require-file", "model.pth", "--require-file", "tamarind_sidecar.json"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stdout
