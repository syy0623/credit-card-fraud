from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix, balanced_accuracy_score, matthews_corrcoef,
    precision_recall_curve, roc_curve)
from xgboost import XGBClassifier

RANDOM_STATE = 42


def _group_stratified_split_indices(y, groups, test_size, random_state=RANDOM_STATE):
    """Split whole duplicate-feature groups while approximately stratifying fraud labels."""
    from sklearn.model_selection import train_test_split
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    # A feature group with conflicting labels is assigned to the minority stratum
    # for partition balancing, while all original rows and labels remain intact.
    group_labels = np.zeros(len(unique_groups), dtype=int)
    np.maximum.at(group_labels, inverse, np.asarray(y, dtype=int))
    train_groups, test_groups = train_test_split(
        unique_groups, test_size=test_size, random_state=random_state, stratify=group_labels)
    train_mask = np.isin(groups, train_groups)
    test_mask = ~train_mask
    return np.flatnonzero(train_mask), np.flatnonzero(test_mask)


def split_and_prepare(df, max_train_samples=None):
    X_raw = df.drop(columns=["Class"]).copy()
    y = df["Class"].astype(int).copy().reset_index(drop=True)
    X_raw = X_raw.reset_index(drop=True)

    # Same feature rows are kept in one group, even if the source labels conflict.
    # This prevents exact duplicate feature vectors from crossing data partitions.
    groups = pd.util.hash_pandas_object(X_raw, index=False).astype("uint64").to_numpy()
    train_pool_idx, test_idx = _group_stratified_split_indices(y, groups, test_size=0.20)
    train_rel_idx, valid_rel_idx = _group_stratified_split_indices(
        y.iloc[train_pool_idx].reset_index(drop=True), groups[train_pool_idx], test_size=0.25)
    train_idx = train_pool_idx[train_rel_idx]
    valid_idx = train_pool_idx[valid_rel_idx]

    # Optional quick-run cap is applied by whole groups, never by individual rows.
    original_train_rows = len(train_idx)
    if max_train_samples is not None and len(train_idx) > max_train_samples:
        rng = np.random.RandomState(RANDOM_STATE)
        unique_groups = pd.unique(groups[train_idx])
        rng.shuffle(unique_groups)
        selected, count = [], 0
        group_sizes = pd.Series(groups[train_idx]).value_counts().to_dict()
        for group in unique_groups:
            selected.append(group)
            count += int(group_sizes[group])
            if count >= max_train_samples:
                break
        keep = set(selected)
        train_idx = train_idx[np.isin(groups[train_idx], list(keep))]

    X = X_raw.copy()
    X["ElapsedHour"] = (X["Time"] / 3600.0).astype(float)
    X = X.drop(columns=["Time"])
    X_train, X_valid, X_test = X.iloc[train_idx].copy(), X.iloc[valid_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_valid, y_test = y.iloc[train_idx].copy(), y.iloc[valid_idx].copy(), y.iloc[test_idx].copy()

    scaler = ColumnTransformer(
        [("amount_elapsed_scaler", StandardScaler(), ["Amount", "ElapsedHour"])],
        remainder="passthrough", verbose_feature_names_out=False)
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=scaler.get_feature_names_out(), index=X_train.index)
    X_valid_s = pd.DataFrame(scaler.transform(X_valid), columns=scaler.get_feature_names_out(), index=X_valid.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=scaler.get_feature_names_out(), index=X_test.index)

    split_info = pd.DataFrame([
        {"split": name, "rows": len(yy), "fraud_count": int(yy.sum()), "fraud_ratio": float(yy.mean()),
         "unique_duplicate_groups": int(pd.Series(groups[idx]).nunique())}
        for name, yy, idx in [("train", y_train, train_idx), ("validation", y_valid, valid_idx), ("test", y_test, test_idx)]
    ])
    split_info["original_train_rows"] = original_train_rows
    split_info["train_sample_cap"] = max_train_samples if max_train_samples is not None else "None"
    # Assert exact feature groups do not leak across partitions.
    group_sets = [set(groups[idx]) for idx in (train_idx, valid_idx, test_idx)]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("重复特征组跨数据集，分组切分失败")
    return X_train_s, X_valid_s, X_test_s, y_train, y_valid, y_test, split_info


def make_experiments(y_train):
    return [
        ("E1_LR_none", "LogisticRegression", "no_resampling", LogisticRegression(max_iter=300, solver="lbfgs", tol=1e-3, random_state=RANDOM_STATE), None),
        ("E2_LR_weight", "LogisticRegression", "class_weight", LogisticRegression(max_iter=300, solver="lbfgs", tol=1e-3, class_weight="balanced", random_state=RANDOM_STATE), None),
        ("E3_LR_under", "LogisticRegression", "random_under_sampling", LogisticRegression(max_iter=300, solver="lbfgs", tol=1e-3, random_state=RANDOM_STATE), RandomUnderSampler(random_state=RANDOM_STATE)),
        ("E4_LR_smote", "LogisticRegression", "SMOTE", LogisticRegression(max_iter=300, solver="lbfgs", tol=1e-3, random_state=RANDOM_STATE), SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE)),
        ("E5_XGB_none", "XGBoost", "no_resampling", XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.05, tree_method="hist", max_bin=64,
            subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", eval_metric="aucpr",
            random_state=RANDOM_STATE, n_jobs=2), None),
        ("E6_XGB_weight", "XGBoost", "scale_pos_weight", XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.05, tree_method="hist", max_bin=64,
            subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", eval_metric="aucpr",
            scale_pos_weight=float((y_train == 0).sum() / max((y_train == 1).sum(), 1)),
            random_state=RANDOM_STATE, n_jobs=2), None),
        ("E7_XGB_smote", "XGBoost", "SMOTE", XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.05, tree_method="hist", max_bin=64,
            subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", eval_metric="aucpr",
            random_state=RANDOM_STATE, n_jobs=2), SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE)),
    ]


def fit_predict(model, sampler, X_train, y_train, X_valid, X_test):
    if sampler is None:
        X_fit, y_fit = X_train, y_train
    else:
        X_fit, y_fit = sampler.fit_resample(X_train, y_train)
    model.fit(X_fit, y_fit)
    return model.predict_proba(X_valid)[:, 1], model.predict_proba(X_test)[:, 1], model


def binary_metrics(y_true, scores, threshold=0.5):
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "AP": float(average_precision_score(y_true, scores)),
            "ROC_AUC": float(roc_auc_score(y_true, scores)),
            "Precision": float(precision_score(y_true, pred, zero_division=0)),
            "Recall": float(recall_score(y_true, pred, zero_division=0)),
            "F1": float(f1_score(y_true, pred, zero_division=0)),
            "Specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "Balanced_Accuracy": float(balanced_accuracy_score(y_true, pred)),
            "MCC": float(matthews_corrcoef(y_true, pred)),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def threshold_table(y_true, scores, grid_size=301):
    """在验证集预测分数的分位点网格上扫描阈值，避免逐个唯一概率做 O(n^2) 计算。"""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    quantiles = np.linspace(0.0, 1.0, grid_size)
    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], np.quantile(scores, quantiles))))
    positives = int(y_true.sum())
    negatives = len(y_true) - positives
    rows = []
    for threshold in thresholds:
        pred = scores >= threshold
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = positives - tp
        tn = negatives - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": float(threshold), "precision": precision, "recall": recall,
                     "f1": f1, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    return pd.DataFrame(rows)


def choose_thresholds(table):
    # All choices are made on validation data only.
    if table.empty:
        raise ValueError("阈值表为空")
    high_recall_pool = table[table.recall >= 0.90]
    high_recall = (high_recall_pool.sort_values(["precision", "threshold"], ascending=[False, False]).iloc[0]
                   if not high_recall_pool.empty else table.sort_values(["recall", "precision"], ascending=[False, False]).iloc[0])
    balanced = table.sort_values(["f1", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
    high_precision_pool = table[table.precision >= 0.50]
    high_precision = (high_precision_pool.sort_values(["recall", "precision"], ascending=[False, False]).iloc[0]
                      if not high_precision_pool.empty else table.sort_values(["precision", "recall"], ascending=[False, False]).iloc[0])
    return {"high_recall": high_recall, "balanced_f1": balanced, "high_precision": high_precision}


def cost_analysis(table, scenarios):
    out = []
    for name, c_fn, c_fp in scenarios:
        t = table.copy()
        t["total_cost"] = t["FN"] * c_fn + t["FP"] * c_fp
        row = t.sort_values(["total_cost", "threshold"]).iloc[0]
        out.append({"scenario": name, "C_FN": c_fn, "C_FP": c_fp,
                    "threshold": float(row.threshold), "FN": int(row.FN), "FP": int(row.FP),
                    "assumed_cost": float(row.total_cost)})
    return pd.DataFrame(out)


def save_curves(y_test, scores_by_name, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, scores in scores_by_name.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, scores):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curves (test set)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(output_dir / "roc_curve.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, scores in scores_by_name.items():
        p, r, _ = precision_recall_curve(y_test, scores)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(y_test, scores):.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(output_dir / "pr_curve.png", dpi=140); plt.close(fig)


def run_experiments(df: pd.DataFrame, output_root: Path, max_train_samples=None):
    Xtr, Xv, Xte, ytr, yv, yte, split_info = split_and_prepare(df, max_train_samples=max_train_samples)
    output_root.mkdir(parents=True, exist_ok=True)
    split_info.to_csv(output_root / "split_distribution.csv", index=False)
    model_rows, valid_scores, test_scores = [], {}, {}
    for exp_id, model_name, sampling, model, sampler in make_experiments(ytr):
        print(f"Running {exp_id} ...", flush=True)
        v_scores, t_scores, fitted = fit_predict(model, sampler, Xtr, ytr, Xv, Xte)
        valid_scores[exp_id], test_scores[exp_id] = v_scores, t_scores
        vm = binary_metrics(yv, v_scores, 0.5)
        tm = binary_metrics(yte, t_scores, 0.5)
        model_rows.append({"experiment": exp_id, "model": model_name, "sampling": sampling,
                           **{f"validation_{k}": v for k, v in vm.items()},
                           **{f"test_{k}": v for k, v in tm.items()}})
    metrics = pd.DataFrame(model_rows).sort_values("validation_AP", ascending=False)
    metrics.to_csv(output_root / "model_metrics.csv", index=False)
    # Model selection uses validation AP, not test metrics.
    selected_id = str(metrics.iloc[0]["experiment"])
    selected_valid = valid_scores[selected_id]
    selected_test = test_scores[selected_id]
    (output_root / "selected_model.json").write_text(json.dumps({"selection_metric": "validation_AP",
        "selected_experiment": selected_id}, indent=2), encoding="utf-8")

    threshold_dir = output_root / "threshold_analysis"
    threshold_dir.mkdir(exist_ok=True)
    val_table = threshold_table(yv.to_numpy(), selected_valid)
    val_table.to_csv(threshold_dir / "validation_threshold_metrics.csv", index=False)
    selected_thresholds = choose_thresholds(val_table)
    strategy_rows = []
    for strategy, row in selected_thresholds.items():
        threshold = float(row.threshold)
        result = binary_metrics(yte, selected_test, threshold)
        strategy_rows.append({"strategy": strategy, "threshold_selected_on_validation": threshold,
                              "validation_Precision": float(row.precision),
                              "validation_Recall": float(row.recall),
                              "validation_F1": float(row.f1),
                              "target_met": bool((row.recall >= 0.90) if strategy == "high_recall" else
                                                 (row.precision >= 0.50) if strategy == "high_precision" else True),
                              **{f"test_{k}": v for k, v in result.items()}})
    pd.DataFrame(strategy_rows).to_csv(threshold_dir / "test_strategy_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(val_table.threshold, val_table.precision, label="Precision")
    ax.plot(val_table.threshold, val_table.recall, label="Recall")
    ax.plot(val_table.threshold, val_table.f1, label="F1")
    ax.set(xlabel="Threshold", ylabel="Score", title=f"Validation threshold analysis: {selected_id}")
    ax.legend(); fig.tight_layout(); fig.savefig(threshold_dir / "threshold_metrics.png", dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(val_table.threshold, val_table.FP, color="#d97757")
    axes[0].set(title="False positives (validation)", xlabel="Threshold", ylabel="Count")
    axes[1].plot(val_table.threshold, val_table.FN, color="#3985cf")
    axes[1].set(title="False negatives (validation)", xlabel="Threshold", ylabel="Count")
    fig.tight_layout(); fig.savefig(threshold_dir / "threshold_fp_fn.png", dpi=140); plt.close(fig)

    from sklearn.metrics import ConfusionMatrixDisplay
    balanced_threshold = float(selected_thresholds["balanced_f1"].threshold)
    balanced_pred = (selected_test >= balanced_threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ConfusionMatrixDisplay.from_predictions(yte, balanced_pred, display_labels=["Normal", "Fraud"],
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"Test confusion matrix · threshold={balanced_threshold:.4f}")
    fig.tight_layout(); fig.savefig(threshold_dir / "confusion_matrix.png", dpi=150); plt.close(fig)

    cost_dir = output_root / "cost_analysis"
    cost_dir.mkdir(exist_ok=True)
    scenarios = [("risk_priority", 100, 1), ("balanced", 10, 1), ("false_positive_sensitive", 1, 1)]
    cost_df = cost_analysis(val_table, scenarios)
    cost_df.to_csv(cost_dir / "validation_optimal_thresholds.csv", index=False)
    cost_test_rows = []
    for _, row in cost_df.iterrows():
        result = binary_metrics(yte, selected_test, float(row.threshold))
        cost_test_rows.append({"scenario": row.scenario, "threshold_selected_on_validation": row.threshold,
                               "assumed_C_FN": row.C_FN, "assumed_C_FP": row.C_FP,
                               "validation_assumed_cost": row.assumed_cost,
                               **{f"test_{k}": v for k, v in result.items()}})
    pd.DataFrame(cost_test_rows).to_csv(cost_dir / "test_cost_scenario_metrics.csv", index=False)

    topk_rows = []
    order = np.argsort(-selected_test)
    for k in [100, 250, 500, 1000, 2000]:
        k_eff = min(k, len(order))
        idx = order[:k_eff]
        tp = int(yte.iloc[idx].sum())
        topk_rows.append({"top_k": k_eff, "fraud_found": tp, "precision_at_k": tp/k_eff,
                          "recall_at_k": tp/int(yte.sum())})
    topk_dir = output_root / "topk"
    topk_dir.mkdir(exist_ok=True)
    pd.DataFrame(topk_rows).to_csv(topk_dir / "topk_review_analysis.csv", index=False)

    save_curves(yte, test_scores, output_root / "model_comparison")
    dashboard_data = {
        "selected_experiment": selected_id,
        "selected_thresholds": {k: float(v.threshold) for k, v in selected_thresholds.items()},
        "dataset": {"rows": int(len(df)), "fraud_count": int(df["Class"].sum()),
                    "fraud_ratio": float(df["Class"].mean()), "duplicate_rows": int(df.duplicated().sum())},
    }
    (output_root / "dashboard_summary.json").write_text(json.dumps(dashboard_data, indent=2), encoding="utf-8")
    summary = ["# 实验运行摘要", "", f"- 模型选择依据：验证集 AP", f"- 验证集选择的方案：`{selected_id}`",
               "- 阈值选择只使用验证集；测试集仅用于最终报告。",
               "- 所有采样方法只作用于训练集；验证集和测试集保持原始类别分布。",
               "- 成本参数为假设权重，不代表真实银行成本。", "- AP 指 Average Precision。"]
    (output_root / "run_summary.md").write_text("\n".join(summary), encoding="utf-8")
    return metrics, selected_id
