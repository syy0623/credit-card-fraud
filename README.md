# Credit Card Fraud Detection & Risk Threshold Analytics

**Interactive dashboard:** https://syy0623.github.io/credit-card-fraud/

基于 Kaggle 公开脱敏信用卡交易数据的离线研究项目。围绕一条完整的分析链路展开：

**数据质量检查 → 类别不平衡处理 → 模型实验对比 → 欺诈识别评估 → 风险阈值选择 → 假设成本分析 → Top-K 人工审核容量模拟。**

> 本项目使用公开脱敏数据，不是银行生产数据。V1–V28 为 PCA 脱敏特征，不应解释为具体业务字段。本项目不包含线上部署、真实交易拦截、线上 A/B 测试或生产监控。

## 1. 在线可视化看板

项目通过 GitHub Pages 展示独立交互式 HTML 看板：

- 数据画像：交易类别分布、重复记录、训练/验证/测试集分布。
- 模型实验：7 组模型方案的测试集 AP、ROC-AUC 和指标明细。
- 风险阈值：验证集 Precision、Recall、F1 曲线，以及测试集策略对比和混淆矩阵。
- 成本与审核：不同假设成本情景、Top-K 审核容量与命中表现。

看板由 `src/dashboard.py` 根据 `outputs/` 中的实验结果生成到 `docs/index.html`。GitHub Pages 使用 `main` 分支的 `/docs` 目录发布。图表由 Plotly CDN 加载，因此访问在线页面时需要网络连接。

## 2. 数据集

数据集：Kaggle *Credit Card Fraud Detection*。完整数据通常为 284,807 笔交易、31 个字段，其中欺诈交易 492 笔，欺诈比例约 0.1727%。

请从 Kaggle 下载 `creditcard.csv` 并放在项目根目录。原始数据文件已加入 `.gitignore`，不建议上传到 GitHub。

字段包括 `Time`、`Amount`、`V1`–`V28` 和 `Class`。`Class=1` 表示欺诈，`Class=0` 表示正常。`Time` 表示相对首笔交易的经过秒数，派生特征 `ElapsedHour` 表示经过小时数，不代表一天中的具体时刻。

项目统计完全重复记录及重复特征组合的标签冲突，但不自动删除重复记录。相同特征值不足以单独证明两笔交易是无效重复。

## 3. 研究设计

### 3.1 分组数据划分与防泄漏

采用近似分层的 60% / 20% / 20% 训练、验证、测试集划分。对完全相同的特征行生成相同分组 ID，并以组为单位划分，避免完全重复特征跨集合。标签冲突组保留原始标签，分组分层时以组内是否包含欺诈标签作为近似分层标签。标准化器只在训练集拟合；欠采样和 SMOTE 只作用于训练集；验证集和测试集保留原始分布。

### 3.2 对照实验

| 实验 | 模型 | 不平衡处理 |
|---|---|---|
| E1 | Logistic Regression | 不采样 |
| E2 | Logistic Regression | class_weight='balanced' |
| E3 | Logistic Regression | Random Under-Sampling |
| E4 | Logistic Regression | SMOTE（目标少数类/多数类比例 0.10） |
| E5 | XGBoost | 不采样 |
| E6 | XGBoost | scale_pos_weight |
| E7 | XGBoost | SMOTE（目标少数类/多数类比例 0.10） |

XGBoost 使用 60 棵树、最大深度 3、学习率 0.05、hist tree method。所有实验使用固定随机种子 42。模型方案依据验证集 Average Precision（AP）选择，不依据测试集指标选择。

### 3.3 评价指标

AP（Average Precision）、ROC-AUC、Precision、Recall、F1、Specificity、Balanced Accuracy、MCC 和混淆矩阵。由于正类极少，不以 Accuracy 作为主要判断依据。AP 是 `average_precision_score` 的结果，不与梯形积分形式的 PR-AUC 混称。

### 3.4 阈值与成本分析

阈值策略只在验证集上选择：高召回（Recall 目标 0.90）、F1 平衡策略、高精确率（Precision 目标 0.50）。选定阈值后再在测试集评估。若验证集无法达到目标，程序会选择最接近目标的可行策略，需结合输出结果判断目标是否实际达成。

成本分析使用假设权重：漏报成本 `C_FN` 和误报成本 `C_FP`。这些权重不是实际银行损失或人工审核成本。Top-K 分析模拟有限审核名额下的排序效果，不代表真实业务容量。

## 4. 当前完整数据实验结果

以下结果由本项目当前代码对完整数据重新运行生成。模型选择依据为验证集 AP，当前选中方案为 `E5_XGB_none`。测试集 AP 为 **0.8017**，ROC-AUC 为 **0.9845**。其他指标和阈值策略以 `outputs/model_metrics.csv`、`outputs/threshold_analysis/` 为准。

注意：这些结果是离线公开数据实验，不代表真实银行风控效果。训练数据中的重复特征分组已隔离，但随机切分仍不能完全代表未来时间分布变化。

## 5. 项目结构

```text
credit-card-fraud/
├── src/
│   ├── data_validation.py
│   ├── analysis.py
│   ├── experiment.py
│   └── dashboard.py
├── tests/
│   └── test_core.py
├── notebooks/
│   └── fraud_analysis.ipynb
├── archive/                 # 历史实验版本
├── outputs/                 # 自动生成的报告、表格和图表
├── docs/
│   └── index.html            # GitHub Pages 展示入口
├── fraud_pipeline.py         # 主入口
└── requirements.txt
```

## 6. 本地运行

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 将 Kaggle 下载的 creditcard.csv 放在项目根目录
python fraud_pipeline.py --data creditcard.csv --output outputs

# 可选：快速试运行；截断训练集的结果仅用于运行检查，不作为完整实验结论
python fraud_pipeline.py --data creditcard.csv --output outputs --max-train-samples 50000

python -m pytest -q
```

运行完成后，脚本会自动生成 `docs/index.html`。本地预览：

```bash
python -m http.server 8000
```

浏览器打开 `http://localhost:8000/docs/`。

## 7. 发布到 GitHub Pages

1. 将项目推送到 GitHub 仓库 `syy0623/credit-card-fraud`。
2. 打开仓库 **Settings → Pages**。
3. 在 **Build and deployment** 中选择 **Deploy from a branch**。
4. Branch 选择 `main`，目录选择 `/docs`，点击 **Save**。
5. 等待 GitHub Pages 部署完成，访问：`https://syy0623.github.io/credit-card-fraud/`。

以后更新实验结果时，重新运行 `python fraud_pipeline.py`，提交并推送 `outputs/` 中需要公开的分析结果和更新后的 `docs/index.html` 即可。不要提交原始 `creditcard.csv`、`.venv/` 或个人 IDE 配置。

## 8. 自动化测试

```bash
python -m pytest -q
```

测试覆盖数据字段校验、缺失/无穷值校验、重复数据保留、指标计算、阈值选择、成本计算、分组切分隔离和阈值统计。

## 9. 局限性

1. 数据为公开脱敏数据，V1–V28 缺少可解释的业务语义。
2. 完全重复特征组被限制在同一个数据子集中，但组级分层是近似方法；含冲突标签的特征组仍保留原始行和标签。
3. 随机分层切分不能完全代表未来时间分布变化；时间外验证可作为后续独立稳健性研究。
4. 公开数据缺少真实欺诈损失、人工审核成本和客户体验成本，成本分析仅为情景假设。
5. 采样方法会改变训练数据类别比例，模型输出概率未经校准不能直接解释为真实风险概率。
6. 本项目为离线建模研究，没有接入银行交易系统，不包含真实拦截、人工复核或线上监控。
