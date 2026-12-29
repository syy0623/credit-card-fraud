from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    d = df.copy()
    d["ElapsedHour"] = d["Time"] / 3600.0
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    counts = d["Class"].value_counts().reindex([0, 1], fill_value=0)
    axes[0, 0].bar(["Normal (0)", "Fraud (1)"], counts.values, color=["#3985cf", "#d97757"])
    axes[0, 0].set_title("Transaction class counts")
    for label, name in [(0, "Normal"), (1, "Fraud")]:
        vals = d.loc[d["Class"] == label, "Amount"].clip(lower=0)
        axes[0, 1].hist(vals, bins=60, alpha=0.55, density=True, label=name)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Transaction amount by class (log density)")
    axes[0, 1].legend()
    for label, name in [(0, "Normal"), (1, "Fraud")]:
        vals = d.loc[d["Class"] == label, "ElapsedHour"]
        axes[1, 0].hist(vals, bins=48, alpha=0.55, density=True, label=name)
    axes[1, 0].set_title("Elapsed hours since first transaction")
    axes[1, 0].set_xlabel("Elapsed hours (not clock time)")
    axes[1, 0].legend()
    medians = d.groupby("Class")["Amount"].median().reindex([0, 1])
    axes[1, 1].bar(["Normal", "Fraud"], medians.values, color=["#3985cf", "#d97757"])
    axes[1, 1].set_title("Median amount by class")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_overview.png", dpi=140)
    plt.close(fig)
