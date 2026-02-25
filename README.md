# Credit Risk Feature Engineering Experiment

基于 Give Me Some Credit 数据集的信用风险预测特征工程实验
探索 Target Encoding 与自定义特征对 XGBoost 模型性能的影响

## 📌 项目简介

本项目系统性地比较了三种特征工程策略在信用违约预测任务中的效果：
Baseline: One-Hot 编码分类变量
Target Encoding: 使用目标编码替代 One-Hot
Target Encoding + 新特征: 在目标编码基础上加入业务导向的新特征

实验表明，合理的特征构造可稳定提升模型 AUC（+0.00042），同时显著降低特征维度。

## 🗂️ 项目结构

credit-risk-feature-engineering/
├── data/                     # 原始数据（不上传到 GitHub）
├── docs/
│   └── feature_engineering_report.md  # 完整实验报告
├── notebooks/
│   └── credit_risk_xgboost.ipynb      # 主实验 Notebook
├── src/
│   ├── feature_encoder.py    # 特征构造与编码函数
│   └── model_trainer.py      # 模型训练与评估函数
├── .gitignore                # 忽略大文件和缓存
└── README.md                 # 本文件

## 🚀 快速开始

克隆仓库
bash
git clone git@github.com:White47/credit-risk-feature-engineering.git
cd credit-risk-feature-engineering

准备数据
从 Kaggle - Give Me Some Credit 下载 cs-training.csv
将文件放入 data/ 目录（需手动创建）：
  bash
  mkdir data

将 cs-training.csv 放入 data/ 文件夹

安装依赖
bash
pip install -r requirements.txt
（若无 requirements.txt，请安装：pandas numpy scikit-learn xgboost jupyter matplotlib）

运行实验
启动 Jupyter Notebook：
  bash
  jupyter notebook
  打开 notebooks/credit_risk_xgboost.ipynb 并按顺序运行

## 📊 实验结果


方法   特征数   AUC (5折CV)

Baseline (One-Hot)   22   0.86174 ± 0.00311

Target Encoding   10   0.86188 ± 0.00336

+ 新特征   14   0.86216 ± 0.00327

✅ 关键发现：
Target Encoding 在减少55%特征维度的同时保持性能
自定义特征（如 DelinquencyRate, TotalLoans）带来稳定提升
模型无过拟合（训练/验证 AUC 一致）

## 🧠 核心新特征


特征   说明

HasIncome   标记用户是否有收入（需特殊处理缺失值）

TotalLoans   总贷款数 = 开放信贷线 + 房贷

DelinquencyRate   逾期率 = 90天逾期次数 / (总贷款数 + 1)

AgeGroup   年龄分组（0-30, 30-50, 50+）

## 📝 报告详情

完整分析见：docs/feature_engineering_report.md

## 🤝 后续方向

[ ] 修复 HasIncome 的缺失值处理（用 -1 替代 median 填充）
[ ] 对 NumberRealEstateLoansOrLines 进行 Target Encoding
[ ] 使用 SHAP 值解释特征贡献
[ ] 尝试 CatBoost（原生支持类别特征）

## 📜 许可证

MIT License
