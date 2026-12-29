from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {"Time", "Amount", "Class"}


def validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要字段: {sorted(missing)}")
    if not set(df["Class"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Class 标签只能包含 0 和 1")
    if df["Class"].isna().any():
        raise ValueError("Class 标签存在缺失值")
    for col in ["Time", "Amount"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col} 必须为数值类型")
        if not pd.Series(df[col]).map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all():
            raise ValueError(f"{col} 存在缺失值或无穷值")
    if (df["Time"] < 0).any() or (df["Amount"] < 0).any():
        raise ValueError("Time 和 Amount 不应包含负值")


def build_quality_report(df: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    validate_schema(df)
    n = len(df)
    dup_mask = df.duplicated(keep=False)
    conflict_groups = 0
    feature_columns = [c for c in df.columns if c != "Class"]
    repeated_features = df.loc[df.duplicated(subset=feature_columns, keep=False)]
    if not repeated_features.empty:
        conflict_groups = int((repeated_features.groupby(feature_columns, dropna=False)["Class"].nunique() > 1).sum())
    class_counts = df["Class"].value_counts().reindex([0, 1], fill_value=0)
    class_df = pd.DataFrame({"class": [0, 1], "count": class_counts.values,
                             "ratio": class_counts.values / n})
    class_df.to_csv(output_dir / "class_distribution.csv", index=False)
    duplicate_df = pd.DataFrame([
        {"metric": "duplicate_rows_keep_false", "value": int(dup_mask.sum())},
        {"metric": "duplicate_rows_after_first", "value": int(df.duplicated().sum())},
        {"metric": "duplicate_label_conflict_groups", "value": conflict_groups},
    ])
    duplicate_df.to_csv(output_dir / "duplicate_analysis.csv", index=False)
    amount_stats = df.groupby("Class")["Amount"].describe().reset_index()
    amount_stats.to_csv(output_dir / "amount_by_class.csv", index=False)
    missing = df.isna().sum().rename_axis("column").reset_index(name="missing_count")
    missing.to_csv(output_dir / "missing_values.csv", index=False)
    report = {
        "rows": int(n), "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_rows_keep_false": int(dup_mask.sum()),
        "duplicate_label_conflict_groups": conflict_groups,
        "normal_count": int(class_counts.loc[0]),
        "fraud_count": int(class_counts.loc[1]),
        "fraud_ratio": float(class_counts.loc[1] / n),
    }
    lines = ["# 数据质量检查报告", "", f"- 数据规模：{n:,} 行 × {df.shape[1]} 列",
             f"- 缺失单元格：{report['missing_cells']:,}",
             f"- 欺诈交易：{report['fraud_count']:,}（{report['fraud_ratio']:.4%}）",
             f"- 完全重复（保留第一条后）：{report['duplicate_rows']:,}",
             f"- 重复记录涉及的行数（keep=False）：{report['duplicate_rows_keep_false']:,}",
             f"- 重复特征组合但标签冲突的组数：{conflict_groups}", "",
             "> 未自动删除重复记录。相同特征组合可能代表重复数据，也可能是数据集中不可区分的独立交易；需结合数据来源判断。",
             "> V1–V28 为 PCA 脱敏特征，不赋予未经证实的业务含义。"]
    (output_dir / "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report
