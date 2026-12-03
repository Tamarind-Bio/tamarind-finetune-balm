"""Unit tests: data preparation, the fixed split, the pKd bounds, vendored-file inventory."""

from __future__ import annotations

import pytest
from conftest import ROOT, write_csv

import balm_core
import train as train_module


def _cfg(path, **kw):
    return train_module.JobConfig(csv_file=str(path), protein_column="p", drug_column="d", label_column="y", **kw)


def test_load_table_drops_rows_missing_any_of_the_three_and_keeps_only_those_columns(tmp_path):
    path = write_csv(tmp_path / "t.csv", ["p", "extra", "d", "y"], [("AAA", "x", "CCO", 5.0), ("", "x", "CCN", 6.0), ("CCC", "x", "", 7.0), ("DDD", "x", "CCC", ""), ("EEE", "x", "CCO", 8.0)])
    table = train_module.load_table(_cfg(path))
    assert list(table.columns) == ["protein", "drug", "label"]
    assert table.to_dict("records") == [{"protein": "AAA", "drug": "CCO", "label": 5.0}, {"protein": "EEE", "drug": "CCO", "label": 8.0}]


def test_load_table_names_the_missing_column(tmp_path):
    path = write_csv(tmp_path / "t.csv", ["p", "d"], [("AAA", "CCO")])
    with pytest.raises(ValueError, match=r"\['y'\] not found"):
        train_module.load_table(_cfg(path))


def test_the_split_is_80_20_with_random_state_42_and_does_not_change(tmp_path):
    from sklearn.model_selection import train_test_split

    path = write_csv(tmp_path / "t.csv", ["p", "d", "y"], [(f"P{i}", f"D{i}", float(i)) for i in range(25)])
    table = train_module.load_table(_cfg(path))
    train, valid = train_module.split_table(table)
    assert (len(train), len(valid)) == (20, 5)
    expected_valid = train_test_split(table, test_size=0.2, random_state=42)[1]["protein"].tolist()
    assert valid["protein"].tolist() == expected_valid
    assert sorted(train["protein"].tolist() + valid["protein"].tolist()) == sorted(table["protein"].tolist())


@pytest.mark.parametrize(
    "repo,bounds",
    [("BALM/bdb-cleaned-r-esm-lokr-chemberta-loha-cosinemse", (1.999999995657055, 10.0)), ("x/leakypdb-y", (0.4, 15.22)), ("x/mpro-y", (4.01, 10.769216066691143))],
)
def test_pkd_bounds_follow_the_checkpoint_repo_id(repo, bounds):
    from balm.models.utils import load_pretrained_pkd_bounds

    assert load_pretrained_pkd_bounds(repo) == bounds


def test_the_vendored_default_config_names_the_three_repos_the_dockerfile_bakes():
    configs = balm_core.load_configs()
    m = configs.model_configs
    assert (m.checkpoint_path, m.protein_model_name_or_path, m.drug_model_name_or_path) == (
        "BALM/bdb-cleaned-r-esm-lokr-chemberta-loha-cosinemse", "facebook/esm2_t30_150M_UR50D", "DeepChem/ChemBERTa-77M-MTR")
    bake = (ROOT / "dev" / "bake_weights.py").read_text()
    assert all(repo in bake for repo in (m.checkpoint_path, m.protein_model_name_or_path, m.drug_model_name_or_path))
    assert m.model_hyperparameters.learning_rate == 0.001  # the fixed learning rate the loop uses
