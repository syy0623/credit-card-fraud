# -*- coding: utf-8 -*-
"""信用卡交易反欺诈 —— 可复现的建模流水线脚本。

流程：读取数据 → 分层切分 → 训练集内不平衡处理（下采样 / SMOTE）
      → 训练逻辑回归 / XGBoost → 用预测概率评估（ROC-AUC / PR-AUC / F1 等）
      → 保存 ROC、PR 曲线图到 outputs/。

用法：python fraud_pipeline.py
依赖：pandas numpy matplotlib scikit-learn imbalanced-learn xgboost
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA_PATH = Path("creditcard.csv")
OUTPUT_DIR = Path("outputs")


def load_data(path=DATA_PATH):
    """读取数据，并派生 Hour 特征。"""
    df = pd.read_csv(path)
    df["Hour"] = df["Time"] // 3600
    features = [c for c in df.columns if c not in ("Class", "Time")]
    return df, features


def split_and_resample(df, features):
    """分层切分 + 训练集内不平衡处理（下采样 / SMOTE），严格避免数据泄漏。"""
    X, y = df[features], df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)

    # 标准化：只用训练集拟合，再变换测试集
    scaler = StandardScaler()
    cols = ["Amount", "Hour"]
    X_train, X_test = X_train.copy(), X_test.copy()
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])

    # 随机下采样（仅训练集）
    fraud_idx = y_train[y_train == 1].index
    normal_idx = y_train[y_train == 0].index
    rng = np.random.RandomState(RANDOM_STATE)
    picked = rng.choice(normal_idx, len(fraud_idx), replace=False)
    under_idx = np.concatenate([fraud_idx, picked])

    # SMOTE 过采样（仅训练集）
    X_os, y_os = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)

    return X_train.loc[under_idx], y_train.loc[under_idx], X_os, y_os, X_test, y_test


def evaluate(name, model, X_test, y_test):
    """用预测概率评估模型，返回指标字典与概率。"""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "模型": name,
        "ROC-AUC": round(roc_auc_score(y_test, proba), 4),
        "PR-AUC": round(average_precision_score(y_test, proba), 4),
        "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
    }
    return metrics, proba


def main():
    df, features = load_data()
    print("数据规模: {} | 欺诈占比: {:.4%}".format(df.shape, df["Class"].mean()))

    X_under, y_under, X_os, y_os, X_test, y_test = split_and_resample(df, features)

    lr = LogisticRegression(C=0.01, penalty="l1", solver="liblinear", max_iter=1000)
    lr.fit(X_under, y_under)
    lr_metrics, lr_proba = evaluate("LogisticRegression(under)", lr, X_test, y_test)

    xgb = XGBClassifier(n_estimators=140, learning_rate=0.1, max_depth=2,
                        min_child_weight=2, gamma=0.5, subsample=0.8,
                        colsample_bytree=0.8, objective="binary:logistic",
                        random_state=RANDOM_STATE, n_jobs=4, eval_metric="auc")
    xgb.fit(X_os, y_os)
    xgb_metrics, xgb_proba = evaluate("XGBoost(SMOTE)", xgb, X_test, y_test)

    result = pd.DataFrame([lr_metrics, xgb_metrics])
    print("\n模型评估结果：")
    print(result.to_string(index=False))

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for proba, name in [(lr_proba, "LR(under)"), (xgb_proba, "XGBoost(SMOTE)")]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        axs[0].plot(fpr, tpr, label="{} AUC={:.3f}".format(name, roc_auc_score(y_test, proba)))
        prec, rec, _ = precision_recall_curve(y_test, proba)
        axs[1].plot(rec, prec, label="{} PR-AUC={:.3f}".format(name, average_precision_score(y_test, proba)))
    axs[0].plot([0, 1], [0, 1], "--", color="gray")
    axs[0].set_title("ROC Curve")
    axs[0].set_xlabel("FPR")
    axs[0].set_ylabel("TPR")
    axs[0].legend()
    axs[1].set_title("Precision-Recall Curve")
    axs[1].set_xlabel("Recall")
    axs[1].set_ylabel("Precision")
    axs[1].legend()
    fig.tight_layout()

    curve_path = OUTPUT_DIR / "roc_pr_curves.png"
    fig.savefig(curve_path, dpi=120)
    print("\n曲线已保存: {}".format(curve_path))


if __name__ == "__main__":
    main()
