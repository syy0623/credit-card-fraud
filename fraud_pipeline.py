# -*- coding: utf-8 -*-
"""可复现的信用卡欺诈识别与风险阈值分析入口。"""
from pathlib import Path
import argparse
import pandas as pd
from src.data_validation import build_quality_report
from src.analysis import run_eda
from src.experiment import run_experiments
from src.dashboard import build_dashboard


def main():
    parser = argparse.ArgumentParser(description="Credit card fraud analysis pipeline")
    parser.add_argument("--data", default="creditcard.csv", help="CSV 数据文件路径")
    parser.add_argument("--output", default="outputs", help="结果输出目录")
    parser.add_argument("--max-train-samples", type=int, default=None, help="可选：限制训练样本数以缩短运行时间；不设置则使用全部训练集")
    args = parser.parse_args()
    data_path = Path(args.data)
    output = Path(args.output)
    if not data_path.exists():
        raise FileNotFoundError(f"找不到数据文件：{data_path.resolve()}。请下载 Kaggle 数据并指定 --data。")
    df = pd.read_csv(data_path)
    quality = build_quality_report(df, output / "data_quality")
    run_eda(df, output / "data_quality")
    print("数据质量摘要：", quality)
    metrics, selected = run_experiments(df, output, max_train_samples=args.max_train_samples)
    print("\n实验指标（按验证集 AP 排序）：")
    cols = ["experiment", "model", "sampling", "validation_AP", "test_AP", "test_ROC_AUC", "test_Precision", "test_Recall", "test_F1"]
    print(metrics[cols].to_string(index=False))
    print(f"\n根据验证集 AP 选出的方案：{selected}")
    dashboard = build_dashboard(output, Path("docs"))
    print(f"交互式看板已生成：{dashboard.resolve()}")
    print(f"结果已写入：{output.resolve()}")


if __name__ == "__main__":
    main()
