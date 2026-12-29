import numpy as np
import pandas as pd
import pytest
from src.data_validation import validate_schema, build_quality_report
from src.experiment import binary_metrics, threshold_table, choose_thresholds, cost_analysis, split_and_prepare


def test_validate_schema_accepts_binary_labels():
    validate_schema(pd.DataFrame({"Time": [0, 1], "Amount": [1.0, 2.0], "Class": [0, 1]}))


def test_validate_schema_rejects_missing_required_column():
    with pytest.raises(ValueError):
        validate_schema(pd.DataFrame({"Amount": [1], "Class": [0]}))


def test_validate_schema_rejects_infinite_amount():
    with pytest.raises(ValueError, match="无穷值"):
        validate_schema(pd.DataFrame({"Time": [0, 1], "Amount": [1.0, np.inf], "Class": [0, 1]}))


def test_quality_report_does_not_drop_duplicates(tmp_path):
    df = pd.DataFrame({"Time": [1, 1, 2], "Amount": [10, 10, 20], "Class": [0, 0, 1]})
    result = build_quality_report(df, tmp_path)
    assert result["duplicate_rows"] == 1
    assert len(df) == 3


def test_binary_metrics_confusion_counts():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.8, 0.7, 0.9])
    result = binary_metrics(y, scores, 0.5)
    assert (result["TN"], result["FP"], result["FN"], result["TP"]) == (1, 1, 0, 2)


def test_threshold_selection_uses_supplied_table():
    table = pd.DataFrame({"threshold": [0.2, 0.5, 0.8], "precision": [0.2, 0.6, 0.9],
                          "recall": [1.0, 0.8, 0.4], "f1": [0.33, 0.69, 0.55],
                          "TN": [1, 2, 3], "FP": [9, 8, 7], "FN": [0, 2, 6], "TP": [10, 8, 4]})
    selected = choose_thresholds(table)
    assert selected["high_recall"].threshold == 0.2
    assert selected["balanced_f1"].threshold == 0.5
    assert selected["high_precision"].threshold == 0.5


def test_cost_analysis_returns_minimum_assumed_cost():
    table = pd.DataFrame({"threshold": [0.2, 0.5], "FN": [0, 2], "FP": [10, 1]})
    result = cost_analysis(table, [("test", 2, 1)])
    assert result.iloc[0].threshold == 0.5


def test_split_and_prepare_has_disjoint_stratified_splits():
    rng = np.random.RandomState(7)
    n = 2000
    df = pd.DataFrame({"Time": np.arange(n), "Amount": rng.lognormal(size=n),
                       "V1": rng.normal(size=n), "Class": np.array([1] * 20 + [0] * (n - 20))})
    Xtr, Xv, Xte, ytr, yv, yte, info = split_and_prepare(df)
    assert len(set(Xtr.index) & set(Xv.index)) == 0
    assert len(set(Xtr.index) & set(Xte.index)) == 0
    assert len(set(Xv.index) & set(Xte.index)) == 0
    assert len(Xtr) + len(Xv) + len(Xte) == n
    assert all(abs(v - 0.01) < 0.003 for v in [ytr.mean(), yv.mean(), yte.mean()])


def test_duplicate_feature_groups_never_cross_splits():
    rng = np.random.RandomState(17)
    base = pd.DataFrame({"Time": np.arange(600), "Amount": rng.lognormal(size=600),
                         "V1": rng.normal(size=600), "Class": np.array([1] * 30 + [0] * 570)})
    duplicated = pd.concat([base, base.iloc[:40]], ignore_index=True)
    Xtr, Xv, Xte, ytr, yv, yte, info = split_and_prepare(duplicated)
    # Reconstruct exact-feature group hashes from original feature columns.
    raw = duplicated.drop(columns=["Class"])
    groups = pd.util.hash_pandas_object(raw, index=False)
    split_groups = [set(groups.iloc[x.index]) for x in (Xtr, Xv, Xte)]
    assert not (split_groups[0] & split_groups[1])
    assert not (split_groups[0] & split_groups[2])
    assert not (split_groups[1] & split_groups[2])


def test_threshold_table_is_bounded_and_counts_reconcile():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    table = threshold_table(y, scores, grid_size=11)
    assert len(table) <= 14
    assert ((table.TN + table.FP) == 3).all()
    assert ((table.FN + table.TP) == 2).all()
